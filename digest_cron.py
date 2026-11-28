import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
import os
import sys
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent.agent import (
    ASSISTANT_NAME,
    DOMAINS,
    MODEL_CHAIN,
    NOTION_TOOLS,
    build_gemini_model,
    get_cached_databases_summary,
    run_with_model_fallback,
    warm_notion_cache,
)
from agent.google_workspace import (
    LOCAL_TZ,
    USER_TIMEZONE_NAME,
    has_google_credentials,
    list_calendar_events,
    search_emails,
)

load_dotenv()

BriefingMode = Literal["morning", "midday", "evening"]

CALENDAR_TOOLS: list[Any] = [list_calendar_events]
GMAIL_TOOLS: list[Any] = [search_emails]


@dataclass(frozen=True)
class ModeSpec:
    """Configuration for a time-aware daily briefing mode."""

    title: str
    window_summary: str
    notion_instructions: str
    calendar_instructions: str
    gmail_instructions: str


MODE_SPECS: dict[BriefingMode, ModeSpec] = {
    "morning": ModeSpec(
        title="Morning Briefing",
        window_summary="Morning (< 10:00 local time)",
        notion_instructions=(
            "1. Active & Overdue Tasks: active tasks (Status != Done) that are overdue or due today ({today_iso}), "
            "plus top active priorities grouped by Domain ({domains_list}).\n"
            "2. Waiting On Blockers: active tasks where Waiting On is non-empty (flag Last Pinged >24h or blank)."
        ),
        calendar_instructions=(
            "Today's Full Schedule: call list_calendar_events for {today_start_iso} to "
            "{today_end_iso} (all Google Calendar events for today)."
        ),
        gmail_instructions=(
            "Top Unread Inbox Emails: call search_emails with "
            "query='is:unread in:inbox -category:promotions -category:social' and max_results=5, "
            "and highlight actionable items."
        ),
    ),
    "midday": ModeSpec(
        title="Midday Check-In",
        window_summary="Midday (10:00–16:59 local time)",
        notion_instructions=(
            "1. Top Uncompleted Tasks Due Today: active tasks (Status != Done) due today ({today_iso}) or overdue, "
            "prioritized concisely by Domain ({domains_list})."
        ),
        calendar_instructions=(
            "Remaining Afternoon Events: call list_calendar_events for {now_iso} to "
            "{today_end_iso} (Google Calendar events from now until midnight)."
        ),
        gmail_instructions=(
            "Top Unread Inbox Emails: call search_emails with "
            "query='is:unread in:inbox -category:promotions -category:social' and max_results=5, "
            "highlighting recent or urgent items (especially since {eight_hours_ago_local})."
        ),
    ),
    "evening": ModeSpec(
        title="Evening Wrap-Up",
        window_summary="Evening (>= 17:00 local time)",
        notion_instructions=(
            "1. Open Tasks Remaining Today: active tasks (Status != Done) due today ({today_iso}) or overdue "
            "that still need attention before end of day.\n"
            "2. Waiting On Blockers: active tasks where Waiting On is non-empty (flag Last Pinged >24h or blank)."
        ),
        calendar_instructions=(
            "Tomorrow's Full Schedule: call list_calendar_events for {tomorrow_start_iso} to "
            "{tomorrow_end_iso} (all Google Calendar events for {tomorrow_label})."
        ),
        gmail_instructions=(
            "Top Unread Inbox Emails: call search_emails with "
            "query='is:unread in:inbox -category:promotions -category:social' and max_results=5, "
            "highlighting unread emails requiring a reply or follow-up."
        ),
    ),
}


def detect_briefing_mode(now_local: datetime | None = None) -> BriefingMode:
    """Determine the briefing mode from the current local hour."""
    current = (now_local or datetime.now(LOCAL_TZ)).astimezone(LOCAL_TZ)
    hour = current.hour
    if hour < 10:
        return "morning"
    if hour < 17:
        return "midday"
    return "evening"


def build_briefing_instruction(
    mode: BriefingMode,
    now_local: datetime | None = None,
    *,
    has_calendar: bool = False,
    has_gmail: bool = False,
) -> str:
    """Build the mode-specific system instruction for the digest agent."""
    current = (now_local or datetime.now(LOCAL_TZ)).astimezone(LOCAL_TZ)
    tomorrow = current + timedelta(days=1)
    today_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    today_end = current.replace(hour=23, minute=59, second=59, microsecond=0)
    now_rounded = current.replace(second=0, microsecond=0)
    tomorrow_start = tomorrow.replace(hour=0, minute=0, second=0, microsecond=0)
    tomorrow_end = tomorrow.replace(hour=23, minute=59, second=59, microsecond=0)

    spec = MODE_SPECS[mode]
    domains_list = ", ".join(DOMAINS)
    fmt_vars = {
        "domains_list": domains_list,
        "today_iso": current.strftime("%Y-%m-%d"),
        "today_label": current.strftime("%Y-%m-%d (%A)"),
        "now_time_local": current.strftime("%H:%M"),
        "now_iso": now_rounded.isoformat(),
        "today_start_iso": today_start.isoformat(),
        "today_end_iso": today_end.isoformat(),
        "eight_hours_ago_local": (current - timedelta(hours=8)).strftime(
            "%Y-%m-%d %H:%M"
        ),
        "tomorrow_start_iso": tomorrow_start.isoformat(),
        "tomorrow_end_iso": tomorrow_end.isoformat(),
        "tomorrow_label": tomorrow.strftime("%Y-%m-%d (%A)"),
    }

    cached_dbs = get_cached_databases_summary()
    db_hint = (
        f"\nCached Notion databases (use these IDs directly with query_notion_database):\n{cached_dbs}\n"
        if cached_dbs
        else ""
    )

    sections = [spec.notion_instructions.format(**fmt_vars)]
    unavailable_sources: list[str] = []

    if has_calendar:
        sections.append(
            f"Google Calendar — {spec.calendar_instructions.format(**fmt_vars)}"
        )
    else:
        unavailable_sources.append("Google Calendar")

    if has_gmail:
        sections.append(f"Gmail — {spec.gmail_instructions.format(**fmt_vars)}")
    else:
        unavailable_sources.append("Gmail")

    rules = [
        "- Keep it concise with simple bullet points, plain text only, and omit empty sections.",
        "- If there are no actionable items across any available source, return the header followed by a brief 1-2 line status summary confirming the Command Center is clear.",
    ]
    if unavailable_sources:
        rules.append(
            f"- Do NOT mention, apologize for, or fabricate data for unconfigured sources "
            f"({', '.join(unavailable_sources)}); simply omit those sections."
        )

    sections_block = "\n".join(sections)
    rules_block = "\n".join(rules)
    return f"""
Today's date and time ({USER_TIMEZONE_NAME}) is {fmt_vars['today_label']} at {fmt_vars['now_time_local']} {current.strftime('%Z')}.
Briefing mode: {spec.title} ({spec.window_summary}).

Query the user's Personal Notion Command Center across all domains ({domains_list})
using query_notion_database (and search_notion if needed), ALWAYS passing
filter_json='{{"property": "Status", "status": {{"does_not_equal": "Done"}}}}' to exclude Status = Done.
{db_hint}
Compile a crisp plain-text Telegram briefing (NO raw ** asterisks or # headers).
Start with a single-line header: "{spec.title} - {fmt_vars['today_label']}"
Include only relevant sections for this {mode} window:
{sections_block}

Rules:
{rules_block}
""".strip()


def create_digest_agent(
    model_name: str = MODEL_CHAIN[0],
    mode: BriefingMode | None = None,
    now_local: datetime | None = None,
) -> LlmAgent:
    """Create the time-aware digest agent for the requested or current local mode."""
    current = (now_local or datetime.now(LOCAL_TZ)).astimezone(LOCAL_TZ)
    resolved_mode = mode or detect_briefing_mode(current)
    creds_ready = has_google_credentials()
    active_calendar_tools = CALENDAR_TOOLS if creds_ready else []
    active_gmail_tools = GMAIL_TOOLS if creds_ready else []
    tools = [*NOTION_TOOLS, *active_calendar_tools, *active_gmail_tools]
    return LlmAgent(
        name="digest_notifier",
        model=build_gemini_model(model_name),
        instruction=build_briefing_instruction(
            resolved_mode,
            current,
            has_calendar=bool(active_calendar_tools),
            has_gmail=bool(active_gmail_tools),
        ),
        tools=tools,
    )


async def send_digest(
    mode: BriefingMode | None = None,
    dry_run: bool = False,
) -> str:
    """Generate the tailored Command Center briefing and send it to Telegram unless dry_run."""
    now_local = datetime.now(LOCAL_TZ)
    resolved_mode = mode or detect_briefing_mode(now_local)

    telegram_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("ALLOWED_TELEGRAM_USER_ID", "").strip()
    if not dry_run:
        if not telegram_token:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN must be set in .env before running digest_cron.py"
            )
        if not chat_id:
            raise ValueError(
                "ALLOWED_TELEGRAM_USER_ID must be set in .env before running digest_cron.py"
            )

    await warm_notion_cache()

    session_service = InMemorySessionService()
    briefing = await run_with_model_fallback(
        agent_factory=lambda m: create_digest_agent(
            m, mode=resolved_mode, now_local=now_local
        ),
        session_service=session_service,
        app_name="digest_cron",
        user_id="cron",
        session_id=f"daily_digest_{resolved_mode}",
        parts=[
            types.Part.from_text(
                text=f"Generate my {resolved_mode} Command Center briefing now."
            )
        ],
        default_reply="",
    )

    if not briefing.strip():
        return ""

    if dry_run:
        print(f"[DRY RUN | mode={resolved_mode}]")
        print(briefing)
        return briefing

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            f"https://api.telegram.org/bot{telegram_token}/sendMessage",
            json={"chat_id": chat_id, "text": briefing},
        )
        resp.raise_for_status()
        print(f"Digest ({resolved_mode}) sent successfully.")
        print(briefing)

    return briefing


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Generate and send {ASSISTANT_NAME}'s time-aware Command Center Telegram briefing."
    )
    parser.add_argument(
        "--mode",
        choices=("morning", "midday", "evening"),
        default=None,
        help=f"Override auto-detected {USER_TIMEZONE_NAME} briefing mode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated briefing to stdout without sending it to Telegram.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    asyncio.run(send_digest(mode=args.mode, dry_run=args.dry_run))
