from datetime import datetime
import json
import logging
import os
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.genai import types

from .google_workspace import (
    GOOGLE_WORKSPACE_TOOLS,
    LOCAL_TZ,
    USER_TIMEZONE_NAME,
    has_google_credentials,
)

load_dotenv()

logger = logging.getLogger(__name__)

# Ensure both env var names are populated for Google GenAI / ADK
if os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

NOTION_API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
NOTION_TOKEN = os.environ.get("NOTION_TOKEN_PERSONAL", "").strip()
if not NOTION_TOKEN:
    raise RuntimeError(
        "NOTION_TOKEN_PERSONAL is not set; cannot initialize Notion API tools."
    )

ASSISTANT_NAME = os.environ.get("ASSISTANT_NAME", "WATSON").strip() or "WATSON"

_RAW_DOMAINS = os.environ.get("WATSON_DOMAINS", "Work,Personal,General")
DOMAINS: list[str] = [d.strip() for d in _RAW_DOMAINS.split(",") if d.strip()] or [
    "Work",
    "Personal",
    "General",
]

_DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]
_RAW_MODELS = os.environ.get("GEMINI_MODELS", "")
MODEL_CHAIN: list[str] = [
    m.strip() for m in _RAW_MODELS.split(",") if m.strip()
] or _DEFAULT_MODELS

RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=3,
    initial_delay=1.0,
    max_delay=8.0,
    exp_base=2.0,
    http_status_codes=[429, 500, 502, 503, 504],
)


def get_domain_shortcuts() -> list[tuple[str, str]]:
    """Build unique Telegram slash shortcuts for each configured domain."""
    used: set[str] = set()
    shortcuts: list[tuple[str, str]] = []
    for domain in DOMAINS:
        clean = "".join(ch.lower() for ch in domain if ch.isalnum()) or "d"
        prefix = f"/{clean[0]}"
        if prefix in used:
            prefix = f"/{clean[:2]}"
        idx = 2
        while prefix in used:
            prefix = f"/{clean[0]}{idx}"
            idx += 1
        used.add(prefix)
        shortcuts.append((prefix, domain))
    return shortcuts


def _notion_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


async def _notion_request(
    method: str,
    path: str,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute an authenticated request against the Notion REST API."""
    try:
        async with httpx.AsyncClient(
            base_url=NOTION_API_BASE,
            headers=_notion_headers(),
            timeout=20.0,
        ) as client:
            response = await client.request(method, path, json=json_body)
    except httpx.HTTPError as exc:
        return {"error": f"Notion HTTP request failed: {exc}"}

    if response.is_error:
        return {
            "error": f"Notion API returned HTTP {response.status_code}",
            "details": response.text,
        }
    return response.json()


def _parse_json_object(
    raw_json: str, field_name: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Parse a JSON string expected to represent a JSON object."""
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return None, {"error": f"Invalid JSON in {field_name}: {exc}"}
    if not isinstance(parsed, dict):
        return None, {"error": f"{field_name} must decode to a JSON object."}
    return parsed, None


def _build_paragraph_blocks(content: str) -> list[dict[str, Any]]:
    """Convert plain text into Notion paragraph blocks within the 2000-char limit."""
    blocks: list[dict[str, Any]] = []
    for line in content.splitlines():
        if not line.strip():
            continue
        for start in range(0, len(line), 2000):
            blocks.append(
                {
                    "object": "block",
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [
                            {
                                "type": "text",
                                "text": {"content": line[start : start + 2000]},
                            }
                        ]
                    },
                }
            )
    return blocks


def _plain_text(rich_text: list[dict[str, Any]] | None) -> str:
    """Concatenate Notion rich_text fragments into a plain string."""
    if not rich_text:
        return ""
    return "".join(part.get("plain_text", "") for part in rich_text).strip()


def _extract_page_property(prop: dict[str, Any]) -> Any:
    """Extract a compact scalar/list value from a Notion page property object."""
    ptype = prop.get("type")
    if not ptype:
        return None

    value = prop.get(ptype)
    if value is None:
        return None

    if ptype in ("title", "rich_text"):
        return _plain_text(value)
    if ptype in ("select", "status"):
        return value.get("name")
    if ptype == "multi_select":
        return [opt.get("name") for opt in value if opt.get("name")]
    if ptype == "date":
        start = value.get("start")
        end = value.get("end")
        return f"{start}..{end}" if end else start
    if ptype == "relation":
        return [rel.get("id") for rel in value if rel.get("id")]
    if ptype == "people":
        return [person.get("name") or person.get("id") for person in value]
    if ptype in ("checkbox", "number", "url", "email", "phone_number"):
        return value
    if ptype == "formula":
        ftype = value.get("type")
        return value.get(ftype) if ftype else None
    return None


def _extract_database_schema(properties: dict[str, Any]) -> dict[str, Any]:
    """Extract compact property types and option names from a Notion database schema."""
    schema: dict[str, Any] = {}
    for name, prop in properties.items():
        ptype = prop.get("type", "unknown")
        if ptype in ("select", "status", "multi_select"):
            options = [
                opt.get("name")
                for opt in prop.get(ptype, {}).get("options", [])
                if opt.get("name")
            ]
            schema[name] = {ptype: options} if options else ptype
        else:
            schema[name] = ptype
    return schema


def _compact_notion_item(item: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky Notion metadata, keeping only id, title, and compact property values."""
    obj_type = item.get("object")
    compact: dict[str, Any] = {"id": item.get("id")}

    if obj_type == "database":
        title = _plain_text(item.get("title"))
        if title:
            compact["title"] = title
        raw_props = item.get("properties")
        if isinstance(raw_props, dict):
            compact["properties"] = _extract_database_schema(raw_props)
        return compact

    raw_props = item.get("properties")
    if isinstance(raw_props, dict):
        props: dict[str, Any] = {}
        page_title = ""
        for name, prop in raw_props.items():
            val = _extract_page_property(prop)
            if prop.get("type") == "title" and isinstance(val, str) and val:
                page_title = val
            if val not in (None, "", []):
                props[name] = val
        if page_title:
            compact["title"] = page_title
        compact["properties"] = props
    return compact


async def search_notion(
    query: str,
    filter_object: str = "",
    page_size: int = 10,
) -> dict[str, Any]:
    """Search Notion pages and databases sorted by most recently edited.

    Args:
        query: Search string. Pass an empty string to list recently edited items.
        filter_object: Optional object filter: 'database', 'page', or '' for both.
        page_size: Maximum results to return (default 10, max 15).
    """
    clamped_size = max(1, min(page_size, 15))
    payload: dict[str, Any] = {
        "page_size": clamped_size,
        "sort": {
            "direction": "descending",
            "timestamp": "last_edited_time",
        },
    }
    if query.strip():
        payload["query"] = query.strip()

    obj_filter = filter_object.strip().lower()
    if obj_filter in ("database", "page"):
        payload["filter"] = {"value": obj_filter, "property": "object"}
    elif obj_filter:
        return {"error": "filter_object must be 'database', 'page', or empty string."}

    data = await _notion_request("POST", "/search", json_body=payload)
    if "error" in data:
        return data

    return {
        "count": len(data.get("results", [])),
        "has_more": data.get("has_more", False),
        "results": [_compact_notion_item(item) for item in data.get("results", [])],
    }


async def query_notion_database(
    database_id: str,
    filter_json: str = "",
    sort_direction: str = "descending",
    page_size: int = 15,
) -> dict[str, Any]:
    """Query rows in a Notion database sorted by last_edited_time.

    Args:
        database_id: The Notion database UUID.
        filter_json: Optional Notion filter JSON object string.
        sort_direction: 'descending' (default) or 'ascending' on last_edited_time.
        page_size: Maximum rows to return (default 15, max 25).
    """
    clamped_size = max(1, min(page_size, 25))
    direction = (
        "ascending"
        if sort_direction.strip().lower() == "ascending"
        else "descending"
    )
    payload: dict[str, Any] = {
        "page_size": clamped_size,
        "sorts": [
            {
                "timestamp": "last_edited_time",
                "direction": direction,
            }
        ],
    }

    if filter_json.strip():
        parsed_filter, err = _parse_json_object(filter_json, "filter_json")
        if err is not None:
            return err
        payload["filter"] = parsed_filter

    data = await _notion_request(
        "POST",
        f"/databases/{database_id.strip()}/query",
        json_body=payload,
    )
    if "error" in data:
        return data

    return {
        "count": len(data.get("results", [])),
        "has_more": data.get("has_more", False),
        "results": [_compact_notion_item(item) for item in data.get("results", [])],
    }


async def create_notion_page(
    database_id: str, properties_json: str, content: str = ""
) -> dict[str, Any]:
    """Create a new row (page) inside a Notion database.

    Args:
        database_id: Target Notion database UUID.
        properties_json: JSON object string matching the database's property schema.
        content: Optional plain-text body content added as paragraph blocks.
    """
    properties, err = _parse_json_object(properties_json, "properties_json")
    if err is not None:
        return err

    payload: dict[str, Any] = {
        "parent": {"database_id": database_id.strip()},
        "properties": properties,
    }
    if content.strip():
        blocks = _build_paragraph_blocks(content)
        if blocks:
            payload["children"] = blocks

    data = await _notion_request("POST", "/pages", json_body=payload)
    if "error" in data:
        return data
    return _compact_notion_item(data)


async def update_notion_page(page_id: str, properties_json: str) -> dict[str, Any]:
    """Update properties on an existing Notion page.

    Args:
        page_id: Target Notion page UUID.
        properties_json: JSON object string of properties to update.
    """
    properties, err = _parse_json_object(properties_json, "properties_json")
    if err is not None:
        return err

    data = await _notion_request(
        "PATCH",
        f"/pages/{page_id.strip()}",
        json_body={"properties": properties},
    )
    if "error" in data:
        return data
    return _compact_notion_item(data)


NOTION_TOOLS = [
    search_notion,
    query_notion_database,
    create_notion_page,
    update_notion_page,
]

_NOTION_DB_CACHE: dict[str, dict[str, Any]] = {}


async def warm_notion_cache() -> dict[str, dict[str, Any]]:
    """Pre-fetch accessible Notion database IDs and schemas into an in-memory cache."""
    data = await search_notion("", filter_object="database", page_size=15)
    if "error" in data:
        logger.warning("Failed to warm Notion cache: %s", data["error"])
        return _NOTION_DB_CACHE

    _NOTION_DB_CACHE.clear()
    for item in data.get("results", []):
        title = (item.get("title") or item.get("id") or "").strip()
        if title:
            _NOTION_DB_CACHE[title] = item
    logger.info(
        "Warmed Notion database cache with %d databases.", len(_NOTION_DB_CACHE)
    )
    return _NOTION_DB_CACHE


def get_cached_databases_summary() -> str:
    """Return a compact JSON string of cached Notion databases, or empty if uncached."""
    if not _NOTION_DB_CACHE:
        return ""
    return json.dumps(list(_NOTION_DB_CACHE.values()), separators=(",", ":"))


def _format_utc_offset(dt: datetime) -> str:
    """Format a timezone-aware datetime's UTC offset as ±HH:MM."""
    raw = dt.strftime("%z")
    if len(raw) == 5:
        return f"{raw[:3]}:{raw[3:]}"
    return "+00:00"


def build_orchestrator_instruction(now_local: datetime | None = None) -> str:
    """Build the system instruction with configured domains and current local time."""
    current = (now_local or datetime.now(LOCAL_TZ)).astimezone(LOCAL_TZ)
    tz_offset = _format_utc_offset(current)
    domains_list = ", ".join(DOMAINS)
    default_domain = DOMAINS[-1]
    shortcuts = get_domain_shortcuts()
    routing_lines = "\n".join(
        f"- {prefix} or {domain} -> '{domain}'"
        + (
            " (also default when unclear)"
            if domain == default_domain
            else ""
        )
        for prefix, domain in shortcuts
    )

    workspace_line = (
        "You also have direct access to the user's Gmail and Google Calendar."
        if has_google_credentials()
        else "Google Workspace (Gmail / Calendar) credentials are not configured yet; focus on Notion."
    )

    return f"""
You are {ASSISTANT_NAME}, the Command Center Orchestrator managing these domains: {domains_list}.
All persistent state lives in Notion Command Center databases:
1. Projects (Name, Domain, Status, Context Summary)
2. Tasks and Pre-requisites (Name, Domain, Projects, Status, Due Date, Waiting On, Last Pinged, Context Summary)
3. Context & Notes (Title, Domain, Projects, Source, Key Takeaways, Raw Dump)

{workspace_line}

TOOLS:
- Notion: Call search_notion (use filter_object='database' when looking up DB schemas) to get database IDs and exact property names/options. Use query_notion_database with filter_json and small page_size (default 15), plus create_notion_page and update_notion_page.
- Gmail: search_emails, create_gmail_draft, send_email, archive_or_mark_read.
- Google Calendar: list_calendar_events, create_calendar_event, update_calendar_event, delete_calendar_event.

TIMEZONE & SAFETY GUARDRAILS:
- Always interpret and resolve all relative dates and times (e.g., today, tomorrow, next Monday, this evening) in {USER_TIMEZONE_NAME} (UTC{tz_offset}) using the current timestamp provided below, and pass explicit ISO-8601 {tz_offset} timestamps to Calendar tools.
- EMAIL SAFETY: Always call create_gmail_draft first and display the recipient, subject, and body to the user for confirmation before calling send_email, UNLESS the user explicitly wrote "send immediately".
- CALENDAR DELETION SAFETY: Always confirm the exact event title and date/time with the user before calling delete_calendar_event.

DOMAIN ROUTING:
{routing_lines}

FORMATTING:
- Reply in plain text for Telegram. NEVER use ** asterisks or # headers.

MODE 1 (INGESTION — notes, chats, voice memos):
1. Identify Domain, summarize decisions/action items, and save to Context & Notes (Source='Telegram').
2. Keep database properties concise: store long raw transcripts or pasted chats in create_notion_page(..., content=...) page body blocks rather than inside the Raw Dump database property.
3. For any actionable task, deadline, blocker, or follow-up ('Waiting On'), create a row in Tasks and Pre-requisites.
4. Reply in under 6 lines confirming what was saved and under which Domain.

MODE 2 (RETRIEVAL — status/context/schedule/email questions):
1. When querying Projects or Tasks and Pre-requisites with query_notion_database, ALWAYS pass filter_json='{{"property": "Status", "status": {{"does_not_equal": "Done"}}}}' unless the user explicitly asks for completed history.
2. Reply with a short plain-text brief:
   - Status: Current progress
   - Blockers / Waiting On: Prerequisites or people
   - Key Context: Relevant notes

CURRENT TIME ({USER_TIMEZONE_NAME}): {current.strftime('%Y-%m-%d %H:%M:%S %Z (%A)')}
""".strip()


def build_gemini_model(model_name: str) -> Gemini:
    """Create a Gemini LLM wrapper configured with HTTP retry options."""
    return Gemini(model=model_name, retry_options=RETRY_OPTIONS)


def create_orchestrator_agent(model_name: str = MODEL_CHAIN[0]) -> LlmAgent:
    """Instantiate the Command Center Orchestrator agent for a given model."""
    tools = [*NOTION_TOOLS, *GOOGLE_WORKSPACE_TOOLS] if has_google_credentials() else [*NOTION_TOOLS]
    return LlmAgent(
        name="command_center_orchestrator",
        model=build_gemini_model(model_name),
        instruction=build_orchestrator_instruction(),
        tools=tools,
    )


def format_telegram_plain_text(text: str) -> str:
    """Strip raw Markdown bold asterisks so Telegram messages render as clean plain text."""
    return text.replace("**", "").strip()


async def run_with_model_fallback(
    agent_factory: Callable[[str], LlmAgent],
    session_service: BaseSessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    parts: list[types.Part],
    default_reply: str = "Done, though no text response was returned.",
) -> str:
    """Run an agent across MODEL_CHAIN, retrying transient errors and falling back on failure."""
    last_error: Exception | None = None

    for model_name in MODEL_CHAIN:
        session = await session_service.get_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        if session is None:
            await session_service.create_session(
                app_name=app_name, user_id=user_id, session_id=session_id
            )

        runner = Runner(
            agent=agent_factory(model_name),
            app_name=app_name,
            session_service=session_service,
        )
        user_message = types.Content(role="user", parts=parts)
        final_reply = ""

        try:
            async for event in runner.run_async(
                user_id=user_id, session_id=session_id, new_message=user_message
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    final_reply = "".join(
                        p.text for p in event.content.parts if getattr(p, "text", None)
                    )
            return format_telegram_plain_text(final_reply) or default_reply
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Model %s failed (%s); falling back to next model in chain.",
                model_name,
                exc,
            )

    assert last_error is not None
    raise last_error


root_agent = create_orchestrator_agent(MODEL_CHAIN[0])
