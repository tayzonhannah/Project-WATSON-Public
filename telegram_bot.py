import os
import sys

if sys.stdout is None or sys.stderr is None:
    _log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watson.log")
    _log_file = open(_log_path, mode="a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_file
    if sys.stderr is None:
        sys.stderr = _log_file

from contextlib import asynccontextmanager
import asyncio
import base64
import hashlib
import hmac
import html
import json
import logging
import re
import secrets
import time
from typing import Any
import urllib.parse

from dotenv import load_dotenv
from google.adk.sessions import InMemorySessionService
from google.genai import types
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
import uvicorn

from agent.agent import (
    ASSISTANT_NAME,
    DOMAINS,
    _NOTION_DB_CACHE,
    create_notion_page,
    create_orchestrator_agent,
    get_domain_shortcuts,
    query_notion_database,
    run_with_model_fallback,
    warm_notion_cache,
)

load_dotenv()
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

APP_NAME = "command_center"
RAW_USER_ID = os.environ.get("ALLOWED_TELEGRAM_USER_ID", "").strip()
ALLOWED_USER_ID = int(RAW_USER_ID) if RAW_USER_ID.isdigit() else None
TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
WATSON_BRIDGE_SECRET = os.environ.get("WATSON_BRIDGE_SECRET", "").strip()

BRIDGE_DOMAIN = (
    os.environ.get("WATSON_BRIDGE_DOMAIN", DOMAINS[0]).strip() or DOMAINS[0]
)
TASKS_DB_ALIASES = ("Tasks and Pre-requisites", "Tasks & Prerequisites")
NOTES_DB_ALIASES = ("Context & Notes", "Context and Notes")
MCP_WATSON_USER_ID = "gemini-mcp"
MCP_WATSON_SESSION_ID = "gemini-mcp"

session_service = InMemorySessionService()
_mcp_watson_lock = asyncio.Lock()


async def run_orchestrator(
    chat_id: str, session_id: str, parts: list[types.Part]
) -> str:
    """Execute the orchestrator in a fresh per-message session to prevent token snowball."""
    try:
        return await run_with_model_fallback(
            agent_factory=create_orchestrator_agent,
            session_service=session_service,
            app_name=APP_NAME,
            user_id=chat_id,
            session_id=session_id,
            parts=parts,
        )
    finally:
        existing = await session_service.get_session(
            app_name=APP_NAME, user_id=chat_id, session_id=session_id
        )
        if existing is not None:
            await session_service.delete_session(
                app_name=APP_NAME, user_id=chat_id, session_id=session_id
            )


def is_authorized(update: Update) -> bool:
    if ALLOWED_USER_ID is None:
        return False
    return bool(update.effective_user and update.effective_user.id == ALLOWED_USER_ID)


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.effective_user or not update.message:
        return

    # Helper mode: if ALLOWED_TELEGRAM_USER_ID isn't set yet, display the user's ID
    if ALLOWED_USER_ID is None:
        await update.message.reply_text(
            f"Setup Mode: Your numeric Telegram User ID is {update.effective_user.id}.\n"
            f"Add ALLOWED_TELEGRAM_USER_ID={update.effective_user.id} to your .env file and restart the bot."
        )
        return

    if not is_authorized(update):
        return

    shortcut_hint = ", ".join(
        f"{prefix} ({domain})" for prefix, domain in get_domain_shortcuts()
    )
    await update.message.reply_text(
        f"{ASSISTANT_NAME} Command Center Orchestrator online.\n"
        f"• Prefix notes/chats with {shortcut_hint}\n"
        "• Send voice notes directly\n"
        "• Ask: 'What do I need to know to finish [task]?' or 'Status of [project]?'"
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update) or not update.message or not update.message.text:
        return
    await update.message.chat.send_action("typing")
    chat_id = str(update.effective_chat.id)
    session_id = f"{chat_id}_{update.message.message_id}"
    try:
        reply = await run_orchestrator(
            chat_id,
            session_id,
            [types.Part.from_text(text=update.message.text)],
        )
        await update.message.reply_text(reply)
    except Exception as e:
        logging.exception("Error processing text message")
        await update.message.reply_text(f"Error: {e}")


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update) or not update.message or not update.message.voice:
        return
    await update.message.chat.send_action("typing")
    chat_id = str(update.effective_chat.id)
    session_id = f"{chat_id}_{update.message.message_id}"
    try:
        voice_file = await context.bot.get_file(update.message.voice.file_id)
        audio_bytes = bytes(await voice_file.download_as_bytearray())
        parts = [
            types.Part.from_text(
                text="Transcribe this voice note, classify the domain, log notes/tasks to Notion, and summarize what you saved."
            ),
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"),
        ]
        reply = await run_orchestrator(chat_id, session_id, parts)
        await update.message.reply_text(reply)
    except Exception as e:
        logging.exception("Error processing voice note")
        await update.message.reply_text(f"Error processing voice note: {e}")


def is_bridge_authorized(request: Request) -> bool:
    """Reject unless WATSON_BRIDGE_SECRET is non-empty and matches Bearer token."""
    if not WATSON_BRIDGE_SECRET:
        return False
    expected = f"Bearer {WATSON_BRIDGE_SECRET}"
    provided = request.headers.get("Authorization", "")
    return hmac.compare_digest(provided, expected)


def _normalize_db_name(name: str) -> str:
    """Normalize Notion database titles so '&' vs 'and' or hyphens match cleanly."""
    normalized = name.lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]", "", normalized)


def _lookup_cached_db(aliases: tuple[str, ...]) -> dict[str, Any] | None:
    for alias in aliases:
        if alias in _NOTION_DB_CACHE:
            return _NOTION_DB_CACHE[alias]
    target_keys = {_normalize_db_name(alias) for alias in aliases}
    for title, entry in _NOTION_DB_CACHE.items():
        if _normalize_db_name(title) in target_keys:
            return entry
    return None


async def _get_notion_database(aliases: tuple[str, ...]) -> dict[str, Any] | None:
    """Resolve a Notion database from the agent schema cache, warming if needed."""
    entry = _lookup_cached_db(aliases)
    if entry is not None:
        return entry
    await warm_notion_cache()
    return _lookup_cached_db(aliases)


def _prop_schema_type(
    schema: dict[str, Any], prop_name: str, default: str = "rich_text"
) -> str:
    """Return the Notion property type string for a property in a cached schema."""
    spec = schema.get(prop_name)
    if isinstance(spec, dict) and spec:
        return next(iter(spec.keys()))
    if isinstance(spec, str) and spec:
        return spec
    return default


def _prop_schema_options(schema: dict[str, Any], prop_name: str) -> list[str]:
    """Return option names for a select/status/multi_select property in a cached schema."""
    spec = schema.get(prop_name)
    if isinstance(spec, dict) and spec:
        options = next(iter(spec.values()))
        if isinstance(options, list):
            return options
    return []


def _find_title_property(schema: dict[str, Any], default: str = "Name") -> str:
    """Find the database's title property key from its cached schema."""
    for prop_name, spec in schema.items():
        if spec == "title":
            return prop_name
    return default


def _rich_text_prop(text: str) -> dict[str, Any]:
    return {"rich_text": [{"type": "text", "text": {"content": text[:2000]}}]}


def _title_prop(text: str) -> dict[str, Any]:
    return {"title": [{"type": "text", "text": {"content": text[:2000]}}]}


def _match_option(options: list[str], value: str) -> str | None:
    lowered = value.strip().lower()
    for opt in options:
        if opt.lower() == lowered:
            return opt
    return None


def _format_note_title(formatted_summary: str, max_len: int = 120) -> str:
    """Derive a concise page title from the first non-empty line of the summary."""
    first_line = next(
        (line.strip() for line in formatted_summary.splitlines() if line.strip()),
        formatted_summary.strip(),
    )
    if len(first_line) <= max_len:
        return first_line
    return first_line[: max_len - 3].rstrip() + "..."


OAUTH_CODE_TTL_SECONDS = 300
OAUTH_ACCESS_TTL_SECONDS = 3600
OAUTH_REFRESH_TTL_SECONDS = 30 * 24 * 3600
OAUTH_CLIENT_PREFIX = "wcli_"
OAUTH_DEFAULT_SCOPE = "mcp:tools"
MCP_SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_domain_context",
        "description": (
            f"Fetch open {BRIDGE_DOMAIN} tasks (Status != Done) and recent {BRIDGE_DOMAIN} notes "
            f"from Notion under Domain='{BRIDGE_DOMAIN}'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "log_domain_update",
        "description": (
            f"Log a {BRIDGE_DOMAIN} summary note (with optional source) and optional "
            f"actionable tasks to Notion under Domain='{BRIDGE_DOMAIN}'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": f"Summary of the {BRIDGE_DOMAIN} update, decision, or notes to save.",
                },
                "source": {
                    "type": "string",
                    "description": "Optional source label (e.g. 'Claude', 'ChatGPT', 'Meeting').",
                },
                "tasks": {
                    "type": "array",
                    "description": f"Optional list of actionable {BRIDGE_DOMAIN} tasks to create.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Task title."},
                            "priority": {
                                "type": "string",
                                "description": "Optional task priority.",
                            },
                            "due_date": {
                                "type": "string",
                                "description": "Optional ISO 8601 due date (YYYY-MM-DD).",
                            },
                            "waiting_on": {
                                "type": "string",
                                "description": "Optional person or blocker being waited on.",
                            },
                        },
                        "required": ["title"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["summary"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "ask_watson",
        "description": (
            f"Pass a prompt directly to {ASSISTANT_NAME} (the Command Center Orchestrator) "
            "using a persistent 'gemini-mcp' session and return the final text response."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": f"The prompt or request to send to {ASSISTANT_NAME}.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "openWorldHint": True,
        },
    },
]


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _sign_token(payload: dict[str, Any]) -> str:
    """Create a stateless HMAC-SHA256 signed token from a JSON payload."""
    if not WATSON_BRIDGE_SECRET:
        raise RuntimeError("WATSON_BRIDGE_SECRET is not configured.")
    raw_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body_b64 = _b64url_encode(raw_json)
    sig = hmac.new(
        WATSON_BRIDGE_SECRET.encode("utf-8"),
        body_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{body_b64}.{_b64url_encode(sig)}"


def _verify_token(
    token: str, expected_typ: str, check_exp: bool = True
) -> dict[str, Any] | None:
    """Verify an HMAC-SHA256 signed token, returning its payload or None."""
    if not WATSON_BRIDGE_SECRET or not token or "." not in token:
        return None
    body_b64, _, sig_b64 = token.partition(".")
    if not body_b64 or not sig_b64 or "." in sig_b64:
        return None

    expected_sig = _b64url_encode(
        hmac.new(
            WATSON_BRIDGE_SECRET.encode("utf-8"),
            body_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
    )
    if not hmac.compare_digest(sig_b64, expected_sig):
        return None

    try:
        payload = json.loads(_b64url_decode(body_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("typ") != expected_typ:
        return None

    if check_exp:
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or time.time() >= exp:
            return None
    return payload


def _get_base_url(request: Request, render_url: str = "") -> str:
    """Resolve the public base URL from RENDER_EXTERNAL_URL or request headers."""
    if render_url:
        return render_url.rstrip("/")
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    if forwarded_proto and forwarded_host:
        return f"{forwarded_proto}://{forwarded_host}".rstrip("/")
    return str(request.base_url).rstrip("/")


def _is_valid_redirect_uri(uri: str) -> bool:
    """Validate that a redirect URI has a non-script scheme."""
    if not uri or any(ch.isspace() for ch in uri):
        return False
    parsed = urllib.parse.urlparse(uri)
    if not parsed.scheme:
        return False
    return parsed.scheme.lower() not in ("javascript", "data", "vbscript")


def _validate_client_and_redirect(client_id: str, redirect_uri: str) -> str | None:
    """Validate client_id and redirect_uri, returning an error description or None."""
    if not client_id:
        return "Missing required parameter: client_id."
    if not _is_valid_redirect_uri(redirect_uri):
        return "Missing or invalid redirect_uri."

    if client_id.startswith(OAUTH_CLIENT_PREFIX):
        client_payload = _verify_token(
            client_id[len(OAUTH_CLIENT_PREFIX) :], expected_typ="client", check_exp=False
        )
        if client_payload is None:
            return "Invalid or unrecognized client_id."
        registered_uris = client_payload.get("redirect_uris") or []
        if registered_uris and redirect_uri not in registered_uris:
            return "redirect_uri does not match registered client redirect_uris."
    return None


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()


def _extract_basic_client_id(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    scheme, _, encoded = auth_header.partition(" ")
    if scheme.lower() != "basic" or not encoded.strip():
        return ""
    try:
        decoded = base64.b64decode(encoded.strip()).decode("utf-8")
        client_id, _, _ = decoded.partition(":")
        return urllib.parse.unquote_plus(client_id)
    except Exception:
        return ""


async def _parse_form_or_json(request: Request) -> dict[str, Any]:
    """Parse application/x-www-form-urlencoded or JSON request bodies without python-multipart."""
    raw_body = await request.body()
    if not raw_body:
        return {}
    content_type = request.headers.get("content-type", "").lower()
    text = raw_body.decode("utf-8")
    if "application/json" in content_type:
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed
    parsed_qs = urllib.parse.parse_qs(text, keep_blank_values=True)
    return {k: v[0] for k, v in parsed_qs.items() if v}


def _oauth_error(
    error: str, description: str, status_code: int = 400
) -> JSONResponse:
    return JSONResponse(
        {"error": error, "error_description": description},
        status_code=status_code,
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


def _issue_token_pair(client_id: str, scope: str) -> JSONResponse:
    """Mint a signed OAuth 2.1 access + refresh token pair."""
    now = int(time.time())
    access_token = _sign_token(
        {
            "typ": "access",
            "sub": "watson-owner",
            "client_id": client_id,
            "scope": scope,
            "iat": now,
            "exp": now + OAUTH_ACCESS_TTL_SECONDS,
            "jti": secrets.token_urlsafe(8),
        }
    )
    refresh_token = _sign_token(
        {
            "typ": "refresh",
            "sub": "watson-owner",
            "client_id": client_id,
            "scope": scope,
            "iat": now,
            "exp": now + OAUTH_REFRESH_TTL_SECONDS,
            "jti": secrets.token_urlsafe(8),
        }
    )
    return JSONResponse(
        {
            "access_token": access_token,
            "token_type": "Bearer",
            "expires_in": OAUTH_ACCESS_TTL_SECONDS,
            "refresh_token": refresh_token,
            "scope": scope,
        },
        status_code=200,
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


def _render_authorize_html(
    *,
    client_id: str,
    redirect_uri: str,
    response_type: str,
    code_challenge: str,
    code_challenge_method: str,
    state: str,
    scope: str,
    error_message: str = "",
) -> str:
    hidden_fields = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": response_type,
        "code_challenge": code_challenge,
        "code_challenge_method": code_challenge_method,
        "state": state,
        "scope": scope,
    }
    inputs_html = "\n".join(
        f'<input type="hidden" name="{html.escape(k, quote=True)}" '
        f'value="{html.escape(v, quote=True)}">'
        for k, v in hidden_fields.items()
    )
    error_html = (
        f'<p class="err">{html.escape(error_message)}</p>' if error_message else ""
    )
    escaped_name = html.escape(ASSISTANT_NAME)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Authorize {escaped_name} MCP</title>
  <style>
    body{{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;
         display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:16px}}
    .card{{background:#1e293b;border:1px solid #334155;border-radius:12px;max-width:420px;
           width:100%;padding:24px;box-sizing:border-box}}
    h1{{font-size:1.25rem;margin:0 0 8px}}
    .meta{{font-size:.875rem;color:#94a3b8;word-break:break-all;margin:0 0 16px}}
    label{{display:block;font-size:.875rem;margin-bottom:6px;color:#cbd5e1}}
    input[type=password]{{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;
                          border:1px solid #475569;background:#0f172a;color:#f8fafc;margin-bottom:14px}}
    button{{width:100%;padding:10px 14px;border:0;border-radius:8px;background:#3b82f6;
            color:#fff;font-weight:600;cursor:pointer}}
    button:hover{{background:#2563eb}}
    .err{{background:#7f1d1d;color:#fecaca;padding:10px 12px;border-radius:8px;font-size:.875rem}}
  </style>
</head>
<body>
  <div class="card">
    <h1>Authorize {escaped_name} MCP</h1>
    <p class="meta">Client: <code>{html.escape(client_id)}</code><br>
    Redirect: <code>{html.escape(redirect_uri)}</code><br>
    Scope: <code>{html.escape(scope)}</code></p>
    {error_html}
    <form method="POST" action="/oauth/authorize">
      {inputs_html}
      <label for="secret">Bridge Secret</label>
      <input id="secret" type="password" name="secret" autocomplete="current-password" required autofocus>
      <button type="submit">Approve &amp; Continue</button>
    </form>
  </div>
</body>
</html>"""


def _parse_log_payload(
    payload: Any,
) -> tuple[str, str, list[dict[str, str | None]]]:
    """Validate and normalize a domain log payload dict."""
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object.")

    raw_summary = payload.get("summary")
    if not isinstance(raw_summary, str) or not raw_summary.strip():
        raise ValueError("'summary' must be a non-empty string.")
    summary = raw_summary.strip()

    raw_source = payload.get("source")
    if raw_source is not None and not isinstance(raw_source, str):
        raise ValueError("'source' must be a string if provided.")
    source = raw_source.strip() if isinstance(raw_source, str) else ""

    raw_tasks = payload.get("tasks")
    if raw_tasks is None:
        return summary, source, []
    if not isinstance(raw_tasks, list):
        raise ValueError("'tasks' must be a list if provided.")

    parsed_tasks: list[dict[str, str | None]] = []
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, dict):
            raise ValueError(f"tasks[{idx}] must be a JSON object.")
        raw_title = item.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            raise ValueError(f"tasks[{idx}].title must be a non-empty string.")

        fields: dict[str, str | None] = {"title": raw_title.strip()}
        for key in ("priority", "due_date", "waiting_on"):
            val = item.get(key)
            if val is None:
                fields[key] = None
            elif isinstance(val, str):
                fields[key] = val.strip() or None
            else:
                raise ValueError(f"tasks[{idx}].{key} must be a string or null.")
        parsed_tasks.append(fields)

    return summary, source, parsed_tasks


def _build_note_properties(
    notes_schema: dict[str, Any], formatted_summary: str, source: str
) -> dict[str, Any]:
    """Build Notion properties for a Context & Notes entry under BRIDGE_DOMAIN."""
    title_key = _find_title_property(notes_schema, default="Title")
    domain_type = _prop_schema_type(notes_schema, "Domain", default="select")
    properties: dict[str, Any] = {
        title_key: _title_prop(_format_note_title(formatted_summary)),
        "Domain": {domain_type: {"name": BRIDGE_DOMAIN}},
    }
    if "Key Takeaways" in notes_schema:
        properties["Key Takeaways"] = _rich_text_prop(formatted_summary)
    if source and "Source" in notes_schema:
        matched_source = _match_option(
            _prop_schema_options(notes_schema, "Source"), source
        )
        if matched_source:
            source_type = _prop_schema_type(notes_schema, "Source", default="select")
            properties["Source"] = {source_type: {"name": matched_source}}
    return properties


def _build_task_properties(
    tasks_schema: dict[str, Any], task: dict[str, str | None]
) -> dict[str, Any]:
    """Build Notion properties for a Tasks & Prerequisites entry under BRIDGE_DOMAIN."""
    title_key = _find_title_property(tasks_schema, default="Name")
    domain_type = _prop_schema_type(tasks_schema, "Domain", default="select")
    properties: dict[str, Any] = {
        title_key: _title_prop(task["title"] or ""),
        "Domain": {domain_type: {"name": BRIDGE_DOMAIN}},
    }

    due_date = task.get("due_date")
    if due_date and "Due Date" in tasks_schema:
        properties["Due Date"] = {"date": {"start": due_date}}

    waiting_on = task.get("waiting_on")
    if waiting_on and "Waiting On" in tasks_schema:
        properties["Waiting On"] = _rich_text_prop(waiting_on)

    if "Status" in tasks_schema:
        status_options = _prop_schema_options(tasks_schema, "Status")
        desired_status = "Waiting" if waiting_on else "Todo"
        matched_status = _match_option(status_options, desired_status)
        if matched_status:
            status_type = _prop_schema_type(tasks_schema, "Status", default="status")
            properties["Status"] = {status_type: {"name": matched_status}}

    priority = task.get("priority")
    if priority:
        if "Priority" in tasks_schema:
            prio_type = _prop_schema_type(tasks_schema, "Priority", default="select")
            if prio_type in ("select", "status"):
                matched_prio = (
                    _match_option(_prop_schema_options(tasks_schema, "Priority"), priority)
                    or priority
                )
                properties["Priority"] = {prio_type: {"name": matched_prio}}
            elif prio_type == "rich_text":
                properties["Priority"] = _rich_text_prop(priority)
        elif "Context Summary" in tasks_schema:
            properties["Context Summary"] = _rich_text_prop(f"Priority: {priority}")

    return properties


async def _fetch_domain_context() -> tuple[dict[str, Any], int]:
    """Fetch open tasks and recent notes from Notion for BRIDGE_DOMAIN."""
    tasks_db, notes_db = await asyncio.gather(
        _get_notion_database(TASKS_DB_ALIASES),
        _get_notion_database(NOTES_DB_ALIASES),
    )
    if tasks_db is None or notes_db is None:
        return {
            "error": "Required Notion databases could not be resolved from cache."
        }, 500

    tasks_schema = tasks_db.get("properties", {})
    notes_schema = notes_db.get("properties", {})
    tasks_domain_type = _prop_schema_type(tasks_schema, "Domain", default="select")
    tasks_status_type = _prop_schema_type(tasks_schema, "Status", default="status")
    notes_domain_type = _prop_schema_type(notes_schema, "Domain", default="select")

    tasks_filter = {
        "and": [
            {"property": "Domain", tasks_domain_type: {"equals": BRIDGE_DOMAIN}},
            {"property": "Status", tasks_status_type: {"does_not_equal": "Done"}},
        ]
    }
    notes_filter = {
        "property": "Domain",
        notes_domain_type: {"equals": BRIDGE_DOMAIN},
    }

    tasks_res, notes_res = await asyncio.gather(
        query_notion_database(
            tasks_db["id"],
            filter_json=json.dumps(tasks_filter),
            sort_direction="descending",
            page_size=15,
        ),
        query_notion_database(
            notes_db["id"],
            filter_json=json.dumps(notes_filter),
            sort_direction="descending",
            page_size=10,
        ),
    )
    if "error" in tasks_res:
        return {
            "error": tasks_res["error"],
            "details": tasks_res.get("details"),
        }, 502
    if "error" in notes_res:
        return {
            "error": notes_res["error"],
            "details": notes_res.get("details"),
        }, 502

    return {
        "domain": BRIDGE_DOMAIN,
        "tasks": tasks_res.get("results", []),
        "notes": notes_res.get("results", []),
    }, 200


async def _write_domain_update(
    summary: str, source: str, tasks_input: list[dict[str, str | None]]
) -> tuple[dict[str, Any], int]:
    """Write a note and optional tasks to Notion for BRIDGE_DOMAIN."""
    notes_db, tasks_db = await asyncio.gather(
        _get_notion_database(NOTES_DB_ALIASES),
        _get_notion_database(TASKS_DB_ALIASES),
    )
    if notes_db is None or (tasks_input and tasks_db is None):
        return {
            "error": "Required Notion databases could not be resolved from cache."
        }, 500

    formatted_summary = f"[{source}] {summary}" if source else summary
    notes_schema = notes_db.get("properties", {})
    note_properties = _build_note_properties(notes_schema, formatted_summary, source)
    note_body = formatted_summary if len(formatted_summary) > 2000 else ""

    note_res = await create_notion_page(
        notes_db["id"], json.dumps(note_properties), content=note_body
    )
    if "error" in note_res:
        return {
            "error": note_res["error"],
            "details": note_res.get("details"),
        }, 502

    created_count = 0
    if tasks_input:
        assert tasks_db is not None
        tasks_schema = tasks_db.get("properties", {})
        task_results = await asyncio.gather(
            *(
                create_notion_page(
                    tasks_db["id"],
                    json.dumps(_build_task_properties(tasks_schema, task)),
                )
                for task in tasks_input
            )
        )
        errors = [res for res in task_results if "error" in res]
        created_count = len(task_results) - len(errors)
        if errors:
            return {
                "error": errors[0]["error"],
                "details": errors[0].get("details"),
                "created_tasks": created_count,
            }, 502

    return {"ok": True, "domain": BRIDGE_DOMAIN, "created_tasks": created_count}, 200


async def ask_watson(prompt: str) -> str:
    """Pass prompt into the ADK runner using a persistent gemini-mcp session ID."""
    async with _mcp_watson_lock:
        return await run_with_model_fallback(
            agent_factory=create_orchestrator_agent,
            session_service=session_service,
            app_name=APP_NAME,
            user_id=MCP_WATSON_USER_ID,
            session_id=MCP_WATSON_SESSION_ID,
            parts=[types.Part.from_text(text=prompt)],
        )


async def health_check(_request: Request) -> JSONResponse:
    """Health check endpoint."""
    return JSONResponse({"status": "ok"})


async def bridge_context(_request: Request) -> JSONResponse:
    """Return open tasks and recent notes from Notion for BRIDGE_DOMAIN."""
    payload, status_code = await _fetch_domain_context()
    return JSONResponse(payload, status_code=status_code)


async def bridge_log(request: Request) -> JSONResponse:
    """Log a summary note and optional tasks to Notion for BRIDGE_DOMAIN."""
    try:
        raw_payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    try:
        summary, source, tasks_input = _parse_log_payload(raw_payload)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    payload, status_code = await _write_domain_update(summary, source, tasks_input)
    return JSONResponse(payload, status_code=status_code)


async def oauth_authorization_server_metadata(request: Request) -> JSONResponse:
    """RFC 8414 OAuth 2.0 Authorization Server Metadata endpoint."""
    base_url = _get_base_url(request, getattr(request.app.state, "render_url", ""))
    return JSONResponse(
        {
            "issuer": base_url,
            "authorization_endpoint": f"{base_url}/oauth/authorize",
            "token_endpoint": f"{base_url}/oauth/token",
            "registration_endpoint": f"{base_url}/oauth/register",
            "scopes_supported": [OAUTH_DEFAULT_SCOPE],
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": ["none"],
            "code_challenge_methods_supported": ["S256"],
        }
    )


async def oauth_protected_resource_metadata(request: Request) -> JSONResponse:
    """RFC 9728 OAuth 2.0 Protected Resource Metadata endpoint."""
    base_url = _get_base_url(request, getattr(request.app.state, "render_url", ""))
    return JSONResponse(
        {
            "resource": f"{base_url}/mcp",
            "authorization_servers": [base_url],
            "scopes_supported": [OAUTH_DEFAULT_SCOPE],
            "bearer_methods_supported": ["header"],
        }
    )


async def oauth_register(request: Request) -> JSONResponse:
    """RFC 7591 stateless Dynamic Client Registration endpoint."""
    if not WATSON_BRIDGE_SECRET:
        return _oauth_error(
            "server_error", "WATSON_BRIDGE_SECRET is not configured.", status_code=500
        )

    try:
        body = await request.json()
    except Exception:
        return _oauth_error("invalid_client_metadata", "Invalid JSON body.")
    if not isinstance(body, dict):
        return _oauth_error(
            "invalid_client_metadata", "Registration payload must be a JSON object."
        )

    raw_redirects = body.get("redirect_uris", [])
    if not isinstance(raw_redirects, list) or not all(
        isinstance(u, str) and _is_valid_redirect_uri(u) for u in raw_redirects
    ):
        return _oauth_error(
            "invalid_redirect_uri",
            "redirect_uris must be a list of valid URI strings.",
        )

    raw_name = body.get("client_name")
    client_name = (
        raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "MCP Client"
    )
    now = int(time.time())
    client_id = OAUTH_CLIENT_PREFIX + _sign_token(
        {
            "typ": "client",
            "redirect_uris": raw_redirects,
            "client_name": client_name,
            "iat": now,
        }
    )
    return JSONResponse(
        {
            "client_id": client_id,
            "client_id_issued_at": now,
            "client_name": client_name,
            "redirect_uris": raw_redirects,
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        },
        status_code=201,
    )


def _validate_authorize_params(
    params: dict[str, str],
) -> tuple[dict[str, str], str | None]:
    """Extract and validate OAuth 2.1 authorization request parameters."""
    client_id = params.get("client_id", "").strip()
    redirect_uri = params.get("redirect_uri", "").strip()
    response_type = params.get("response_type", "").strip()
    code_challenge = params.get("code_challenge", "").strip()
    code_challenge_method = params.get("code_challenge_method", "").strip()
    state = params.get("state", "")
    scope = params.get("scope", "").strip() or OAUTH_DEFAULT_SCOPE

    client_err = _validate_client_and_redirect(client_id, redirect_uri)
    if client_err:
        return {}, client_err
    if response_type != "code":
        return {}, "response_type must be 'code'."
    if not code_challenge:
        return {}, "Missing required PKCE code_challenge."
    if code_challenge_method != "S256":
        return {}, "code_challenge_method must be 'S256'."

    return {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": response_type,
        "code_challenge": code_challenge,
        "code_challenge_method": code_challenge_method,
        "state": state,
        "scope": scope,
    }, None


async def oauth_authorize(request: Request) -> Response:
    """OAuth 2.1 single-user authorization endpoint (GET form & POST secret verification)."""
    if not WATSON_BRIDGE_SECRET:
        return _oauth_error(
            "server_error", "WATSON_BRIDGE_SECRET is not configured.", status_code=500
        )

    if request.method == "GET":
        raw_params = dict(request.query_params)
        cleaned, err = _validate_authorize_params(raw_params)
        if err:
            return _oauth_error("invalid_request", err, status_code=400)
        return HTMLResponse(_render_authorize_html(**cleaned))

    try:
        form_data = await _parse_form_or_json(request)
    except Exception:
        return _oauth_error("invalid_request", "Malformed request body.", status_code=400)

    str_params = {k: str(v) for k, v in form_data.items() if v is not None}
    cleaned, err = _validate_authorize_params(str_params)
    if err:
        return _oauth_error("invalid_request", err, status_code=400)

    submitted_secret = str_params.get("secret") or str_params.get("password") or ""
    if not submitted_secret or not hmac.compare_digest(
        submitted_secret, WATSON_BRIDGE_SECRET
    ):
        return HTMLResponse(
            _render_authorize_html(**cleaned, error_message="Invalid bridge secret."),
            status_code=403,
        )

    now = int(time.time())
    auth_code = _sign_token(
        {
            "typ": "code",
            "client_id": cleaned["client_id"],
            "redirect_uri": cleaned["redirect_uri"],
            "code_challenge": cleaned["code_challenge"],
            "code_challenge_method": "S256",
            "scope": cleaned["scope"],
            "iat": now,
            "exp": now + OAUTH_CODE_TTL_SECONDS,
            "jti": secrets.token_urlsafe(8),
        }
    )

    parts = urllib.parse.urlsplit(cleaned["redirect_uri"])
    query_items = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    query_items.append(("code", auth_code))
    if cleaned["state"]:
        query_items.append(("state", cleaned["state"]))
    redirect_target = urllib.parse.urlunsplit(
        parts._replace(query=urllib.parse.urlencode(query_items))
    )
    return RedirectResponse(url=redirect_target, status_code=302)


async def oauth_token(request: Request) -> JSONResponse:
    """OAuth 2.1 token endpoint supporting authorization_code (PKCE S256) and refresh_token."""
    if not WATSON_BRIDGE_SECRET:
        return _oauth_error(
            "server_error", "WATSON_BRIDGE_SECRET is not configured.", status_code=500
        )

    try:
        form_data = await _parse_form_or_json(request)
    except Exception:
        return _oauth_error("invalid_request", "Malformed token request body.")

    grant_type = str(form_data.get("grant_type", "")).strip()
    basic_client_id = _extract_basic_client_id(request)
    provided_client_id = str(form_data.get("client_id", "")).strip() or basic_client_id

    if grant_type == "authorization_code":
        code = str(form_data.get("code", "")).strip()
        redirect_uri = str(form_data.get("redirect_uri", "")).strip()
        code_verifier = str(form_data.get("code_verifier", "")).strip()

        code_payload = _verify_token(code, expected_typ="code")
        if code_payload is None:
            return _oauth_error("invalid_grant", "Invalid or expired authorization code.")
        if provided_client_id != code_payload.get("client_id"):
            return _oauth_error("invalid_grant", "client_id mismatch.")
        if redirect_uri != code_payload.get("redirect_uri"):
            return _oauth_error("invalid_grant", "redirect_uri mismatch.")
        if not code_verifier:
            return _oauth_error("invalid_grant", "Missing code_verifier.")

        try:
            digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
        except UnicodeEncodeError:
            return _oauth_error("invalid_grant", "Invalid code_verifier encoding.")
        computed_challenge = _b64url_encode(digest)
        if not hmac.compare_digest(
            computed_challenge, str(code_payload.get("code_challenge", ""))
        ):
            return _oauth_error("invalid_grant", "PKCE verification failed.")

        scope = str(code_payload.get("scope") or OAUTH_DEFAULT_SCOPE)
        return _issue_token_pair(str(code_payload["client_id"]), scope)

    if grant_type == "refresh_token":
        refresh_token = str(form_data.get("refresh_token", "")).strip()
        refresh_payload = _verify_token(refresh_token, expected_typ="refresh")
        if refresh_payload is None:
            return _oauth_error("invalid_grant", "Invalid or expired refresh_token.")
        if provided_client_id and provided_client_id != refresh_payload.get("client_id"):
            return _oauth_error("invalid_grant", "client_id mismatch.")

        scope = str(
            form_data.get("scope")
            or refresh_payload.get("scope")
            or OAUTH_DEFAULT_SCOPE
        ).strip()
        return _issue_token_pair(str(refresh_payload["client_id"]), scope)

    return _oauth_error(
        "unsupported_grant_type",
        "Supported grant_types are 'authorization_code' and 'refresh_token'.",
    )


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": result})


def _jsonrpc_error(
    req_id: Any, code: int, message: str, status_code: int = 200
) -> JSONResponse:
    return JSONResponse(
        {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}},
        status_code=status_code,
    )


def _mcp_tool_text_result(
    req_id: Any, text: str, is_error: bool = False
) -> JSONResponse:
    return _jsonrpc_result(
        req_id,
        {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        },
    )


def _mcp_tool_error(req_id: Any, message: str) -> JSONResponse:
    return _mcp_tool_text_result(req_id, json.dumps({"error": message}), is_error=True)


async def mcp_endpoint(request: Request) -> Response:
    """Streamable HTTP MCP server endpoint implementing Notion and Orchestrator tools."""
    base_url = _get_base_url(request, getattr(request.app.state, "render_url", ""))
    token = _extract_bearer_token(request)
    if _verify_token(token, expected_typ="access") is None:
        return JSONResponse(
            {"error": "Unauthorized"},
            status_code=401,
            headers={
                "WWW-Authenticate": (
                    f'Bearer resource_metadata="{base_url}/.well-known/oauth-protected-resource"'
                )
            },
        )

    try:
        payload = await request.json()
    except Exception:
        return _jsonrpc_error(None, -32700, "Parse error", status_code=400)

    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return _jsonrpc_error(
            payload.get("id") if isinstance(payload, dict) else None,
            -32600,
            "Invalid Request",
            status_code=400,
        )

    method = payload.get("method")
    if not isinstance(method, str) or not method:
        return _jsonrpc_error(
            payload.get("id"), -32600, "Invalid Request", status_code=400
        )

    has_id = "id" in payload
    req_id = payload.get("id")
    params = payload.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        return _jsonrpc_error(req_id, -32602, "Invalid params")

    if method == "notifications/initialized" or (
        method.startswith("notifications/") and not has_id
    ):
        if not has_id:
            return Response(status_code=202)
        return _jsonrpc_result(req_id, {})

    if not has_id:
        return Response(status_code=202)

    if method == "initialize":
        requested_version = params.get("protocolVersion")
        protocol_version = (
            requested_version
            if requested_version in MCP_SUPPORTED_VERSIONS
            else MCP_SUPPORTED_VERSIONS[0]
        )
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "watson-mcp", "version": "1.0.0"},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": MCP_TOOLS})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _jsonrpc_error(req_id, -32602, "Tool arguments must be an object.")

        if tool_name == "get_domain_context":
            result_data, status_code = await _fetch_domain_context()
            return _mcp_tool_text_result(
                req_id, json.dumps(result_data), is_error=status_code >= 400
            )

        if tool_name == "log_domain_update":
            try:
                summary, source, tasks_input = _parse_log_payload(arguments)
            except ValueError as exc:
                return _mcp_tool_error(req_id, str(exc))
            result_data, status_code = await _write_domain_update(
                summary, source, tasks_input
            )
            return _mcp_tool_text_result(
                req_id, json.dumps(result_data), is_error=status_code >= 400
            )

        if tool_name == "ask_watson":
            raw_prompt = arguments.get("prompt")
            if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                return _mcp_tool_error(req_id, "'prompt' must be a non-empty string.")
            try:
                reply = await ask_watson(raw_prompt.strip())
            except Exception as exc:
                logging.exception("Error running ask_watson MCP tool")
                return _mcp_tool_error(req_id, str(exc))
            return _mcp_tool_text_result(req_id, reply, is_error=False)

        return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}")

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


async def telegram_webhook(request: Request) -> JSONResponse:
    """Receive Telegram webhook updates and push them onto PTB's update_queue."""
    application: Application = request.app.state.telegram_app
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    update = Update.de_json(payload, application.bot)
    if update is not None:
        await application.update_queue.put(update)
    return JSONResponse({"ok": True})


def build_telegram_application(use_updater: bool = True) -> Application:
    """Build the python-telegram-bot Application with registered handlers."""
    builder = Application.builder().token(TELEGRAM_TOKEN)
    if not use_updater:
        builder = builder.updater(None)
    application = builder.build()
    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(MessageHandler(filters.VOICE, handle_voice))
    application.add_handler(MessageHandler(filters.TEXT, handle_text))
    return application


def create_web_app(application: Application, render_url: str = "") -> Starlette:
    """Create the Starlette ASGI app serving Telegram webhooks, OAuth 2.1, and MCP."""

    @asynccontextmanager
    async def lifespan(app: Starlette):
        app.state.telegram_app = application
        app.state.render_url = render_url.rstrip("/") if render_url else ""
        await warm_notion_cache()
        await application.initialize()
        await application.start()
        try:
            if render_url:
                await application.bot.set_webhook(url=f"{render_url}/{TELEGRAM_TOKEN}")
            yield
        finally:
            if application.running:
                await application.stop()
            await application.shutdown()

    async def _verify_bridge_auth(request: Request, call_next):
        if (
            request.url.path == "/api/bridge"
            or request.url.path.startswith("/api/bridge/")
        ) and not is_bridge_authorized(request):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return await call_next(request)

    routes = [
        Route("/", health_check, methods=["GET"]),
        Route(
            "/.well-known/oauth-authorization-server",
            oauth_authorization_server_metadata,
            methods=["GET"],
        ),
        Route(
            "/.well-known/oauth-protected-resource",
            oauth_protected_resource_metadata,
            methods=["GET"],
        ),
        Route(
            "/.well-known/oauth-protected-resource/mcp",
            oauth_protected_resource_metadata,
            methods=["GET"],
        ),
        Route("/oauth/register", oauth_register, methods=["POST"]),
        Route("/oauth/authorize", oauth_authorize, methods=["GET", "POST"]),
        Route("/oauth/token", oauth_token, methods=["POST"]),
        Route("/mcp", mcp_endpoint, methods=["POST"]),
        Route("/api/bridge/context", bridge_context, methods=["GET"]),
        Route("/api/bridge/log", bridge_log, methods=["POST"]),
        Route(f"/{TELEGRAM_TOKEN}", telegram_webhook, methods=["POST"]),
    ]
    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "Accept",
                "Mcp-Session-Id",
                "MCP-Protocol-Version",
            ],
            expose_headers=["WWW-Authenticate", "Mcp-Session-Id"],
        ),
        Middleware(BaseHTTPMiddleware, dispatch=_verify_bridge_auth),
    ]
    web_app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)
    web_app.state.telegram_app = application
    web_app.state.render_url = render_url.rstrip("/") if render_url else ""
    return web_app


def main():
    if ALLOWED_USER_ID is None:
        logging.warning(
            "ALLOWED_TELEGRAM_USER_ID is blank. Send /start to your bot to retrieve your ID."
        )

    render_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if render_url:
        application = build_telegram_application(use_updater=False)
        web_app = create_web_app(application=application, render_url=render_url)
        port = int(os.environ.get("PORT", 10000))
        print(
            f"{ASSISTANT_NAME} is online and listening for webhooks, OAuth, and MCP on port {port}..."
        )
        uvicorn.run(web_app, host="0.0.0.0", port=port)
    else:
        application = build_telegram_application(use_updater=True)
        print(f"{ASSISTANT_NAME} is online and polling Telegram...")
        application.run_polling()


if __name__ == "__main__":
    main()
