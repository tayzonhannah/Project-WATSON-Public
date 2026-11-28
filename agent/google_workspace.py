import asyncio
import base64
from datetime import datetime
from email.message import EmailMessage
import html
import logging
import os
import re
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

USER_TIMEZONE_NAME = os.environ.get("USER_TIMEZONE", "UTC").strip() or "UTC"
LOCAL_TZ = ZoneInfo(USER_TIMEZONE_NAME)
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3/calendars/primary"

_TOKEN_EXPIRY_BUFFER_SECONDS = 60.0
_BODY_PREVIEW_MAX_CHARS = 600

_ACCESS_TOKEN: str | None = None
_TOKEN_EXPIRES_AT: float = 0.0


def _read_google_credentials() -> tuple[dict[str, str], list[str]]:
    """Read OAuth client credentials and refresh token from environment variables."""
    creds = {
        "client_id": os.environ.get("GOOGLE_CLIENT_ID", "").strip(),
        "client_secret": os.environ.get("GOOGLE_CLIENT_SECRET", "").strip(),
        "refresh_token": os.environ.get("GOOGLE_REFRESH_TOKEN", "").strip(),
    }
    env_map = {
        "client_id": "GOOGLE_CLIENT_ID",
        "client_secret": "GOOGLE_CLIENT_SECRET",
        "refresh_token": "GOOGLE_REFRESH_TOKEN",
    }
    missing = [env_name for key, env_name in env_map.items() if not creds[key]]
    return creds, missing


def has_google_credentials() -> bool:
    """Return True when all required Google OAuth environment variables are configured."""
    _, missing = _read_google_credentials()
    return not missing


def _clear_token_cache() -> None:
    global _ACCESS_TOKEN, _TOKEN_EXPIRES_AT
    _ACCESS_TOKEN = None
    _TOKEN_EXPIRES_AT = 0.0


async def _get_access_token(
    client: httpx.AsyncClient,
    *,
    force_refresh: bool = False,
) -> tuple[str | None, str | None]:
    """Return a valid in-memory Google OAuth access token or a clear string error."""
    global _ACCESS_TOKEN, _TOKEN_EXPIRES_AT

    creds, missing = _read_google_credentials()
    if missing:
        return (
            None,
            f"Error: Missing Google Workspace credentials ({', '.join(missing)}). "
            "Set them in .env or environment variables.",
        )

    now = time.monotonic()
    if (
        not force_refresh
        and _ACCESS_TOKEN
        and now < (_TOKEN_EXPIRES_AT - _TOKEN_EXPIRY_BUFFER_SECONDS)
    ):
        return _ACCESS_TOKEN, None

    try:
        response = await client.post(
            OAUTH_TOKEN_URL,
            data={
                "client_id": creds["client_id"],
                "client_secret": creds["client_secret"],
                "refresh_token": creds["refresh_token"],
                "grant_type": "refresh_token",
            },
        )
    except httpx.HTTPError as exc:
        _clear_token_cache()
        return None, f"Error: Failed to reach Google OAuth token endpoint: {exc}"

    if response.is_error:
        _clear_token_cache()
        return (
            None,
            f"Error: Google OAuth token refresh failed (HTTP {response.status_code}): "
            f"{response.text}",
        )

    try:
        token_data = response.json()
    except ValueError as exc:
        _clear_token_cache()
        return None, f"Error: Invalid JSON from Google OAuth token endpoint: {exc}"

    access_token = str(token_data.get("access_token", "")).strip()
    if not access_token:
        _clear_token_cache()
        return None, "Error: Google OAuth response did not include an access_token."

    expires_in = float(token_data.get("expires_in", 3600))
    _ACCESS_TOKEN = access_token
    _TOKEN_EXPIRES_AT = time.monotonic() + max(expires_in, 0.0)
    return _ACCESS_TOKEN, None


async def _google_request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Execute an authenticated Google REST API request with automatic token refresh."""
    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=20.0)
    try:
        token, token_err = await _get_access_token(active_client)
        if token_err:
            return None, token_err

        for attempt in range(2):
            headers = {"Authorization": f"Bearer {token}"}
            try:
                response = await active_client.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json_body,
                )
            except httpx.HTTPError as exc:
                return None, f"Error: Google API HTTP request failed: {exc}"

            if response.status_code == 401 and attempt == 0:
                token, token_err = await _get_access_token(
                    active_client, force_refresh=True
                )
                if token_err:
                    return None, token_err
                continue

            if response.is_error:
                return (
                    None,
                    f"Error: Google API returned HTTP {response.status_code}: "
                    f"{response.text}",
                )

            if response.status_code == 204 or not response.content:
                return {}, None

            try:
                return response.json(), None
            except ValueError as exc:
                return None, f"Error: Invalid JSON in Google API response: {exc}"

        return None, "Error: Google API authorization failed after token refresh."
    finally:
        if owns_client:
            await active_client.aclose()


def _decode_base64url(data: str) -> str:
    """Decode Gmail base64url-encoded content into UTF-8 text."""
    if not data:
        return ""
    padded = data + "=" * (-len(data) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode(
            "utf-8", errors="replace"
        )
    except Exception:
        return ""


def _strip_html(raw_html: str) -> str:
    """Convert an HTML fragment into collapsed plain text."""
    without_scripts = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    without_tags = re.sub(r"<[^>]+>", " ", without_scripts)
    return html.unescape(without_tags)


def _extract_body_parts(
    payload: dict[str, Any],
    plain_parts: list[str],
    html_parts: list[str],
) -> None:
    """Recursively collect plain-text and HTML body segments from a MIME payload."""
    mime_type = str(payload.get("mimeType", "")).lower()
    body_data = payload.get("body", {}).get("data", "")

    if mime_type == "text/plain" and body_data:
        decoded = _decode_base64url(body_data)
        if decoded.strip():
            plain_parts.append(decoded)
    elif mime_type == "text/html" and body_data:
        decoded = _decode_base64url(body_data)
        if decoded.strip():
            html_parts.append(decoded)

    for part in payload.get("parts") or []:
        if isinstance(part, dict):
            _extract_body_parts(part, plain_parts, html_parts)


def _extract_body_preview(payload: dict[str, Any]) -> str:
    """Extract a clean plain-text body preview from a Gmail message payload."""
    plain_parts: list[str] = []
    html_parts: list[str] = []
    _extract_body_parts(payload, plain_parts, html_parts)

    if plain_parts:
        raw_text = "\n".join(plain_parts)
    elif html_parts:
        raw_text = _strip_html("\n".join(html_parts))
    else:
        raw_text = _decode_base64url(payload.get("body", {}).get("data", ""))

    collapsed = re.sub(r"\s+", " ", raw_text).strip()
    if len(collapsed) > _BODY_PREVIEW_MAX_CHARS:
        return collapsed[:_BODY_PREVIEW_MAX_CHARS].rstrip() + "..."
    return collapsed


def _extract_headers(payload: dict[str, Any]) -> dict[str, str]:
    """Extract case-insensitive headers from a Gmail message payload."""
    headers: dict[str, str] = {}
    for item in payload.get("headers") or []:
        name = str(item.get("name", "")).strip().lower()
        value = str(item.get("value", "")).strip()
        if name and value:
            headers[name] = value
    return headers


def _compact_gmail_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Summarize a full Gmail message into key metadata, snippet, and body preview."""
    payload = msg.get("payload") or {}
    headers = _extract_headers(payload)
    return {
        "id": msg.get("id", ""),
        "thread_id": msg.get("threadId", ""),
        "from": headers.get("from", ""),
        "subject": headers.get("subject", "(No subject)"),
        "date": headers.get("date", ""),
        "snippet": html.unescape(msg.get("snippet", "")),
        "body_preview": _extract_body_preview(payload),
        "label_ids": msg.get("labelIds", []),
    }


async def _fetch_thread_reply_headers(
    client: httpx.AsyncClient, thread_id: str
) -> dict[str, str]:
    """Fetch Message-ID and References from the latest message in a thread for clean replies."""
    data, err = await _google_request(
        "GET",
        f"{GMAIL_API_BASE}/threads/{thread_id}",
        params={
            "format": "metadata",
            "metadataHeaders": ["Message-ID", "References"],
        },
        client=client,
    )
    if err or not data:
        return {}

    messages = data.get("messages") or []
    if not messages:
        return {}
    latest_headers = _extract_headers(messages[-1].get("payload") or {})
    reply_headers: dict[str, str] = {}
    msg_id = latest_headers.get("message-id")
    refs = latest_headers.get("references")
    if msg_id:
        reply_headers["In-Reply-To"] = msg_id
        reply_headers["References"] = f"{refs} {msg_id}".strip() if refs else msg_id
    return reply_headers


def _build_rfc2822_raw(
    to: str,
    subject: str,
    body: str,
    reply_headers: dict[str, str] | None = None,
) -> str:
    """Construct a base64url-encoded RFC 2822 email message."""
    msg = EmailMessage()
    msg["To"] = to.strip()
    msg["Subject"] = subject
    if reply_headers:
        for key, value in reply_headers.items():
            msg[key] = value
    msg.set_content(body)
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


async def _prepare_gmail_message_payload(
    to: str,
    subject: str,
    body: str,
    thread_id: str | None,
    client: httpx.AsyncClient,
) -> dict[str, Any]:
    """Build a Gmail API message object with raw RFC 2822 content and optional threadId."""
    clean_thread = thread_id.strip() if thread_id and thread_id.strip() else None
    reply_headers = (
        await _fetch_thread_reply_headers(client, clean_thread)
        if clean_thread
        else {}
    )
    raw = _build_rfc2822_raw(to, subject, body, reply_headers=reply_headers)
    message_obj: dict[str, Any] = {"raw": raw}
    if clean_thread:
        message_obj["threadId"] = clean_thread
    return message_obj


async def search_emails(query: str, max_results: int = 10) -> dict[str, Any] | str:
    """Search Gmail messages and fetch From, Subject, Date, snippet, and body preview.

    Args:
        query: Gmail search query (e.g., 'is:unread in:inbox', 'from:alice@example.com').
        max_results: Maximum number of messages to return (1-50, default 10).
    """
    clamped = max(1, min(max_results, 50))
    params: dict[str, Any] = {"maxResults": clamped}
    if query.strip():
        params["q"] = query.strip()

    async with httpx.AsyncClient(timeout=20.0) as client:
        list_data, err = await _google_request(
            "GET",
            f"{GMAIL_API_BASE}/messages",
            params=params,
            client=client,
        )
        if err:
            return err
        assert list_data is not None

        refs = list_data.get("messages") or []
        if not refs:
            return {"count": 0, "messages": []}

        detail_results = await asyncio.gather(
            *[
                _google_request(
                    "GET",
                    f"{GMAIL_API_BASE}/messages/{ref['id']}",
                    params={"format": "full"},
                    client=client,
                )
                for ref in refs
                if ref.get("id")
            ]
        )

    messages: list[dict[str, Any]] = []
    for detail, detail_err in detail_results:
        if detail_err:
            logger.warning("Failed to fetch Gmail message detail: %s", detail_err)
            continue
        if detail:
            messages.append(_compact_gmail_message(detail))

    return {"count": len(messages), "messages": messages}


async def create_gmail_draft(
    to: str,
    subject: str,
    body: str,
    thread_id: str | None = None,
) -> dict[str, Any] | str:
    """Create a Gmail draft containing a base64url-encoded RFC 2822 message.

    Args:
        to: Recipient email address(es).
        subject: Email subject line.
        body: Plain-text email body.
        thread_id: Optional Gmail thread ID to attach this draft as a reply.
    """
    if not to.strip():
        return "Error: Recipient 'to' cannot be empty."

    async with httpx.AsyncClient(timeout=20.0) as client:
        message_obj = await _prepare_gmail_message_payload(
            to, subject, body, thread_id, client
        )
        data, err = await _google_request(
            "POST",
            f"{GMAIL_API_BASE}/drafts",
            json_body={"message": message_obj},
            client=client,
        )
        if err:
            return err
        assert data is not None

    msg_meta = data.get("message") or {}
    return {
        "draft_id": data.get("id", ""),
        "message_id": msg_meta.get("id", ""),
        "thread_id": msg_meta.get("threadId", thread_id or ""),
        "to": to.strip(),
        "subject": subject,
        "status": "draft_created",
    }


async def send_email(
    to: str,
    subject: str,
    body: str,
    thread_id: str | None = None,
) -> dict[str, Any] | str:
    """Send an email directly via Gmail messages/send.

    Args:
        to: Recipient email address(es).
        subject: Email subject line.
        body: Plain-text email body.
        thread_id: Optional Gmail thread ID to send this message as a reply.
    """
    if not to.strip():
        return "Error: Recipient 'to' cannot be empty."

    async with httpx.AsyncClient(timeout=20.0) as client:
        message_obj = await _prepare_gmail_message_payload(
            to, subject, body, thread_id, client
        )
        data, err = await _google_request(
            "POST",
            f"{GMAIL_API_BASE}/messages/send",
            json_body=message_obj,
            client=client,
        )
        if err:
            return err
        assert data is not None

    return {
        "message_id": data.get("id", ""),
        "thread_id": data.get("threadId", thread_id or ""),
        "label_ids": data.get("labelIds", []),
        "to": to.strip(),
        "subject": subject,
        "status": "sent",
    }


async def archive_or_mark_read(
    message_ids: list[str],
    mark_read: bool = True,
    archive: bool = False,
) -> dict[str, Any] | str:
    """Remove UNREAD and/or INBOX labels from Gmail messages using messages/batchModify.

    Args:
        message_ids: List of Gmail message IDs to update.
        mark_read: If True (default), remove the UNREAD label.
        archive: If True, remove the INBOX label.
    """
    clean_ids = [mid.strip() for mid in message_ids if mid and mid.strip()]
    if not clean_ids:
        return "Error: message_ids must contain at least one valid message ID."

    remove_labels: list[str] = []
    if mark_read:
        remove_labels.append("UNREAD")
    if archive:
        remove_labels.append("INBOX")
    if not remove_labels:
        return "Error: At least one of mark_read or archive must be True."

    _, err = await _google_request(
        "POST",
        f"{GMAIL_API_BASE}/messages/batchModify",
        json_body={"ids": clean_ids, "removeLabelIds": remove_labels},
    )
    if err:
        return err

    return {
        "updated_count": len(clean_ids),
        "message_ids": clean_ids,
        "removed_labels": remove_labels,
        "status": "updated",
    }


_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_local_iso(
    dt_str: str, *, end_of_day: bool = False
) -> tuple[str | None, str | None]:
    """Normalize a date or ISO-8601 string into an RFC 3339 timestamp in LOCAL_TZ."""
    cleaned = dt_str.strip()
    if not cleaned:
        return None, "Error: Timestamp cannot be empty."

    if _DATE_ONLY_RE.match(cleaned):
        year, month, day = (int(part) for part in cleaned.split("-"))
        dt = datetime(
            year,
            month,
            day,
            23 if end_of_day else 0,
            59 if end_of_day else 0,
            59 if end_of_day else 0,
            tzinfo=LOCAL_TZ,
        )
        return dt.isoformat(), None

    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return (
            None,
            f"Error: Invalid ISO datetime '{dt_str}'. Expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS±HH:MM.",
        )

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=LOCAL_TZ)
    return parsed.isoformat(), None


def _build_event_time(iso_str: str) -> tuple[dict[str, str] | None, str | None]:
    """Build a Google Calendar start/end object in USER_TIMEZONE_NAME."""
    cleaned = iso_str.strip()
    if _DATE_ONLY_RE.match(cleaned):
        return {"date": cleaned}, None

    normalized, err = _normalize_local_iso(cleaned)
    if err:
        return None, err
    assert normalized is not None
    return {"dateTime": normalized, "timeZone": USER_TIMEZONE_NAME}, None


def _compact_calendar_event(event: dict[str, Any]) -> dict[str, Any]:
    """Summarize a Google Calendar event into essential fields."""
    start_obj = event.get("start") or {}
    end_obj = event.get("end") or {}
    description = (event.get("description") or "").strip()
    if len(description) > 300:
        description = description[:300].rstrip() + "..."

    compact: dict[str, Any] = {
        "id": event.get("id", ""),
        "summary": event.get("summary") or "(No title)",
        "start": start_obj.get("dateTime") or start_obj.get("date") or "",
        "end": end_obj.get("dateTime") or end_obj.get("date") or "",
        "status": event.get("status", ""),
    }
    if event.get("location"):
        compact["location"] = event["location"]
    if description:
        compact["description"] = description
    if event.get("htmlLink"):
        compact["html_link"] = event["htmlLink"]
    attendees = [
        {
            "email": att.get("email", ""),
            "response_status": att.get("responseStatus", ""),
        }
        for att in (event.get("attendees") or [])
        if att.get("email")
    ]
    if attendees:
        compact["attendees"] = attendees
    return compact


async def list_calendar_events(
    start_iso: str,
    end_iso: str,
    query: str | None = None,
) -> dict[str, Any] | str:
    """List Google Calendar events on the primary calendar in the configured local timezone.

    Args:
        start_iso: Range start in ISO-8601 (e.g., '2026-11-18T00:00:00+00:00' or '2026-11-18').
        end_iso: Range end in ISO-8601 (e.g., '2026-11-21T23:59:59+00:00' or '2026-11-21').
        query: Optional free-text search filter across event fields.
    """
    time_min, err = _normalize_local_iso(start_iso, end_of_day=False)
    if err:
        return err
    time_max, err = _normalize_local_iso(end_iso, end_of_day=True)
    if err:
        return err

    params: dict[str, Any] = {
        "timeMin": time_min,
        "timeMax": time_max,
        "singleEvents": "true",
        "orderBy": "startTime",
        "timeZone": USER_TIMEZONE_NAME,
        "maxResults": 50,
    }
    if query and query.strip():
        params["q"] = query.strip()

    data, err = await _google_request(
        "GET",
        f"{CALENDAR_API_BASE}/events",
        params=params,
    )
    if err:
        return err
    assert data is not None

    events = [_compact_calendar_event(item) for item in (data.get("items") or [])]
    return {
        "count": len(events),
        "timezone": USER_TIMEZONE_NAME,
        "events": events,
    }


async def create_calendar_event(
    summary: str,
    start_iso: str,
    end_iso: str,
    description: str = "",
    location: str = "",
    attendees: list[str] | None = None,
) -> dict[str, Any] | str:
    """Create an event on the primary Google Calendar in the configured local timezone.

    Args:
        summary: Event title.
        start_iso: Event start ISO-8601 timestamp (or YYYY-MM-DD for all-day).
        end_iso: Event end ISO-8601 timestamp (or YYYY-MM-DD for all-day).
        description: Optional event notes/description.
        location: Optional physical location or meeting link.
        attendees: Optional list of attendee email addresses.
    """
    if not summary.strip():
        return "Error: Event summary cannot be empty."

    start_obj, err = _build_event_time(start_iso)
    if err:
        return err
    end_obj, err = _build_event_time(end_iso)
    if err:
        return err

    payload: dict[str, Any] = {
        "summary": summary.strip(),
        "start": start_obj,
        "end": end_obj,
    }
    if description.strip():
        payload["description"] = description.strip()
    if location.strip():
        payload["location"] = location.strip()
    if attendees:
        clean_attendees = [
            {"email": email.strip()} for email in attendees if email and email.strip()
        ]
        if clean_attendees:
            payload["attendees"] = clean_attendees

    data, err = await _google_request(
        "POST",
        f"{CALENDAR_API_BASE}/events",
        json_body=payload,
    )
    if err:
        return err
    assert data is not None
    return _compact_calendar_event(data)


async def update_calendar_event(
    event_id: str,
    summary: str | None = None,
    start_iso: str | None = None,
    end_iso: str | None = None,
    location: str | None = None,
) -> dict[str, Any] | str:
    """Update fields on an existing primary Google Calendar event.

    Args:
        event_id: Google Calendar event ID.
        summary: Optional new event title.
        start_iso: Optional new start ISO-8601 timestamp.
        end_iso: Optional new end ISO-8601 timestamp.
        location: Optional new location string.
    """
    clean_id = event_id.strip()
    if not clean_id:
        return "Error: event_id cannot be empty."

    patch_body: dict[str, Any] = {}
    if summary is not None:
        patch_body["summary"] = summary.strip()
    if start_iso is not None:
        start_obj, err = _build_event_time(start_iso)
        if err:
            return err
        patch_body["start"] = start_obj
    if end_iso is not None:
        end_obj, err = _build_event_time(end_iso)
        if err:
            return err
        patch_body["end"] = end_obj
    if location is not None:
        patch_body["location"] = location.strip()

    if not patch_body:
        return "Error: Provide at least one field to update (summary, start_iso, end_iso, or location)."

    data, err = await _google_request(
        "PATCH",
        f"{CALENDAR_API_BASE}/events/{clean_id}",
        json_body=patch_body,
    )
    if err:
        return err
    assert data is not None
    return _compact_calendar_event(data)


async def delete_calendar_event(event_id: str) -> dict[str, Any] | str:
    """Delete an event from the primary Google Calendar.

    Args:
        event_id: Google Calendar event ID to delete.
    """
    clean_id = event_id.strip()
    if not clean_id:
        return "Error: event_id cannot be empty."

    _, err = await _google_request(
        "DELETE",
        f"{CALENDAR_API_BASE}/events/{clean_id}",
    )
    if err:
        return err
    return {"event_id": clean_id, "status": "deleted"}


GMAIL_TOOLS = [
    search_emails,
    create_gmail_draft,
    send_email,
    archive_or_mark_read,
]

CALENDAR_TOOLS = [
    list_calendar_events,
    create_calendar_event,
    update_calendar_event,
    delete_calendar_event,
]

GOOGLE_WORKSPACE_TOOLS = [
    *GMAIL_TOOLS,
    *CALENDAR_TOOLS,
]
