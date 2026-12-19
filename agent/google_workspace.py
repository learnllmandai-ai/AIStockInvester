"""Google Workspace tools (Gmail, Drive, and Calendar) using OAuth access tokens."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any, Callable

import httpx

GMAIL_BASE_URL = "https://gmail.googleapis.com/gmail/v1/users/me"
DRIVE_BASE_URL = "https://www.googleapis.com/drive/v3"
CALENDAR_BASE_URL = "https://www.googleapis.com/calendar/v3"

_GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
_GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"


def _missing_token_error() -> dict[str, Any]:
    return {
        "error": (
            "Google Workspace access token is not available. Sign in with Google "
            "(ensure expose_tokens = ['id', 'access'] and Workspace scopes are configured "
            "in .streamlit/secrets.toml, then log out and back in) or paste an OAuth "
            "access token in the sidebar."
        )
    }


def _request_json(
    client: httpx.Client,
    method: str,
    url: str,
    token: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    try:
        resp = client.request(method, url, headers=headers, params=params, json=json_body)
    except Exception as exc:
        return {"error": f"Request to Google Workspace failed: {exc}"}

    if resp.status_code >= 400:
        detail: str
        try:
            payload = resp.json()
            detail = payload.get("error", {}).get("message", resp.text[:400])
        except Exception:
            detail = resp.text[:400]
        return {"error": f"Google API returned {resp.status_code}: {detail}"}

    try:
        data = resp.json()
        return data if isinstance(data, dict) else {"data": data}
    except Exception:
        return {"text": resp.text}


def _extract_headers(headers_list: list[dict[str, str]]) -> dict[str, str]:
    wanted = {"subject", "from", "to", "date"}
    out: dict[str, str] = {}
    for item in headers_list:
        name = str(item.get("name", "")).lower()
        if name in wanted:
            out[name] = str(item.get("value", ""))
    return out


def build_google_workspace_tools(
    token_provider: Callable[[], str | None],
    http_client: httpx.Client | None = None,
) -> list[Callable[..., dict[str, Any]]]:
    """Create Gmail, Drive, and Calendar tool callables using an OAuth token provider.

    Args:
        token_provider: Zero-argument callable returning the current Google OAuth
            access token, or None when not signed in.
        http_client: Optional httpx.Client instance (useful for testing).

    Returns:
        List of Google Workspace tool callables for Gemini function calling.
    """
    client = http_client or httpx.Client(timeout=15.0)

    def _get_token() -> str | None:
        token = token_provider()
        if isinstance(token, str) and token.strip():
            return token.strip()
        return None

    def gmail_search_messages(query: str = "in:inbox", max_results: int = 10) -> dict[str, Any]:
        """Search Gmail messages and return subjects, senders, dates, and snippets.

        Args:
            query: Gmail search query such as "in:inbox", "is:unread", or "from:alice@example.com".
            max_results: Maximum number of messages to return (1 to 20).

        Returns:
            Dictionary containing matching message summaries or an error message.
        """
        token = _get_token()
        if not token:
            return _missing_token_error()

        limit = max(1, min(int(max_results), 20))
        listing = _request_json(
            client,
            "GET",
            f"{GMAIL_BASE_URL}/messages",
            token,
            params={"q": query, "maxResults": limit},
        )
        if "error" in listing:
            return listing

        items = listing.get("messages", []) or []
        messages: list[dict[str, Any]] = []
        for item in items:
            msg_id = item.get("id")
            if not msg_id:
                continue
            detail = _request_json(
                client,
                "GET",
                f"{GMAIL_BASE_URL}/messages/{msg_id}",
                token,
                params={
                    "format": "metadata",
                    "metadataHeaders": ["Subject", "From", "To", "Date"],
                },
            )
            if "error" in detail:
                messages.append({"id": msg_id, "error": detail["error"]})
                continue
            hdrs = _extract_headers(detail.get("payload", {}).get("headers", []))
            messages.append(
                {
                    "id": msg_id,
                    "thread_id": detail.get("threadId"),
                    "subject": hdrs.get("subject", "(no subject)"),
                    "from": hdrs.get("from", ""),
                    "date": hdrs.get("date", ""),
                    "snippet": detail.get("snippet", ""),
                }
            )
        return {"query": query, "count": len(messages), "messages": messages}

    def gmail_send_message(to: str, subject: str, body: str) -> dict[str, Any]:
        """Send an email using the signed-in user's Gmail account.

        Args:
            to: Recipient email address.
            subject: Email subject line.
            body: Plain-text email body.

        Returns:
            Dictionary confirming the sent message ID or an error message.
        """
        token = _get_token()
        if not token:
            return _missing_token_error()

        msg = EmailMessage()
        msg["To"] = to.strip()
        msg["Subject"] = subject.strip()
        msg.set_content(body)
        encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

        res = _request_json(
            client,
            "POST",
            f"{GMAIL_BASE_URL}/messages/send",
            token,
            json_body={"raw": encoded},
        )
        if "error" in res:
            return res
        return {
            "status": "sent",
            "id": res.get("id"),
            "thread_id": res.get("threadId"),
            "to": to.strip(),
            "subject": subject.strip(),
        }

    def drive_search_files(query: str = "", max_results: int = 10) -> dict[str, Any]:
        """Search files in the user's Google Drive by name.

        Args:
            query: Optional case-insensitive filename substring. Leave empty for recent files.
            max_results: Maximum number of files to return (1 to 25).

        Returns:
            Dictionary with matching Drive files and metadata.
        """
        token = _get_token()
        if not token:
            return _missing_token_error()

        limit = max(1, min(int(max_results), 25))
        q_parts = ["trashed = false"]
        clean_q = query.strip().replace("\\", "\\\\").replace("'", "\\'")
        if clean_q:
            q_parts.append(f"name contains '{clean_q}'")

        res = _request_json(
            client,
            "GET",
            f"{DRIVE_BASE_URL}/files",
            token,
            params={
                "q": " and ".join(q_parts),
                "pageSize": limit,
                "orderBy": "modifiedTime desc",
                "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
            },
        )
        if "error" in res:
            return res
        files = res.get("files", []) or []
        return {"query": query, "count": len(files), "files": files}

    def drive_read_file(file_id: str) -> dict[str, Any]:
        """Read text content from a Google Doc, Sheet, or plain-text Drive file.

        Args:
            file_id: Google Drive file ID (returned by drive_search_files).

        Returns:
            Dictionary with file metadata and extracted text (truncated to 15000 chars).
        """
        token = _get_token()
        if not token:
            return _missing_token_error()

        clean_id = file_id.strip()
        if not clean_id:
            return {"error": "file_id must not be empty."}

        meta = _request_json(
            client,
            "GET",
            f"{DRIVE_BASE_URL}/files/{clean_id}",
            token,
            params={"fields": "id,name,mimeType"},
        )
        if "error" in meta:
            return meta

        mime = str(meta.get("mimeType", ""))
        headers = {"Authorization": f"Bearer {token}"}
        try:
            if mime == _GOOGLE_DOC_MIME:
                resp = client.get(
                    f"{DRIVE_BASE_URL}/files/{clean_id}/export",
                    headers=headers,
                    params={"mimeType": "text/plain"},
                )
            elif mime == _GOOGLE_SHEET_MIME:
                resp = client.get(
                    f"{DRIVE_BASE_URL}/files/{clean_id}/export",
                    headers=headers,
                    params={"mimeType": "text/csv"},
                )
            else:
                resp = client.get(
                    f"{DRIVE_BASE_URL}/files/{clean_id}",
                    headers=headers,
                    params={"alt": "media"},
                )
        except Exception as exc:
            return {"error": f"Failed to read Drive file '{clean_id}': {exc}"}

        if resp.status_code >= 400:
            return {"error": f"Drive API returned {resp.status_code}: {resp.text[:400]}"}

        text = resp.content[:150_000].decode("utf-8", errors="replace")
        return {
            "id": meta.get("id", clean_id),
            "name": meta.get("name", ""),
            "mime_type": mime,
            "truncated": len(text) > 15_000,
            "content": text[:15_000],
        }

    def calendar_list_events(days_ahead: int = 7, max_results: int = 10) -> dict[str, Any]:
        """List upcoming events from the user's primary Google Calendar.

        Args:
            days_ahead: Number of days forward from now to search (1 to 90).
            max_results: Maximum number of events to return (1 to 25).

        Returns:
            Dictionary containing upcoming events or an error message.
        """
        token = _get_token()
        if not token:
            return _missing_token_error()

        horizon = max(1, min(int(days_ahead), 90))
        limit = max(1, min(int(max_results), 25))
        now = datetime.now(timezone.utc)
        end = now + timedelta(days=horizon)

        res = _request_json(
            client,
            "GET",
            f"{CALENDAR_BASE_URL}/calendars/primary/events",
            token,
            params={
                "timeMin": now.isoformat(),
                "timeMax": end.isoformat(),
                "maxResults": limit,
                "singleEvents": "true",
                "orderBy": "startTime",
            },
        )
        if "error" in res:
            return res

        events = [
            {
                "id": ev.get("id"),
                "summary": ev.get("summary", "(untitled)"),
                "start": ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date"),
                "end": ev.get("end", {}).get("dateTime") or ev.get("end", {}).get("date"),
                "location": ev.get("location", ""),
                "html_link": ev.get("htmlLink", ""),
            }
            for ev in (res.get("items", []) or [])
        ]
        return {"days_ahead": horizon, "count": len(events), "events": events}

    def calendar_create_event(
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
    ) -> dict[str, Any]:
        """Create a new event on the user's primary Google Calendar.

        Args:
            summary: Event title.
            start_iso: Start timestamp in ISO 8601 format with timezone (e.g. "2026-12-15T14:00:00Z").
            end_iso: End timestamp in ISO 8601 format with timezone (e.g. "2026-12-15T15:00:00Z").
            description: Optional event description.

        Returns:
            Dictionary with the created event ID and link, or an error message.
        """
        token = _get_token()
        if not token:
            return _missing_token_error()

        payload: dict[str, Any] = {
            "summary": summary.strip(),
            "start": {"dateTime": start_iso.strip()},
            "end": {"dateTime": end_iso.strip()},
        }
        if description.strip():
            payload["description"] = description.strip()

        res = _request_json(
            client,
            "POST",
            f"{CALENDAR_BASE_URL}/calendars/primary/events",
            token,
            json_body=payload,
        )
        if "error" in res:
            return res
        return {
            "status": "created",
            "id": res.get("id"),
            "summary": res.get("summary"),
            "html_link": res.get("htmlLink", ""),
        }

    return [
        gmail_search_messages,
        gmail_send_message,
        drive_search_files,
        drive_read_file,
        calendar_list_events,
        calendar_create_event,
    ]
