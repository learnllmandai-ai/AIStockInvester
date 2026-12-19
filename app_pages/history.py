"""Observable activity history for the current browser session."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import streamlit as st

from app_shared import APP_NAME


def _paper_history_path(user_id: str) -> Path:
    """Build the worker audit path without importing the worker module."""
    user_hash = sha256(user_id.encode("ascii")).hexdigest()[:24]
    return Path(__file__).resolve().parents[1] / "app_data" / f"paper-trader-{user_hash}.history.jsonl"


def _render_details(details: object) -> None:
    if isinstance(details, (dict, list)):
        st.json(details)
    else:
        st.code(str(details))


def _load_paper_history() -> list[dict[str, object]]:
    user_id = st.session_state.get("credential_user_id")
    if not user_id:
        return []
    path = _paper_history_path(user_id)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    except OSError as exc:
        return [{"kind": "error", "message": f"Could not read paper monitor history: {exc}"}]
    events: list[dict[str, object]] = []
    for line in lines[-500:]:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return list(reversed(events))


st.markdown(
    f"""
    <div class="nova-hero">
        <div class="nova-eyebrow">{APP_NAME} / audit trail</div>
        <h1>Activity history</h1>
        <p>Review the requests, tools, outcomes, and errors from this browser session.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(
    "This shows observable actions and concise outcomes. Private hidden chain-of-thought is not recorded.",
    icon=":material/visibility:",
)

st.subheader("Autonomous paper monitor", anchor=False)
paper_history = _load_paper_history()
if not paper_history:
    st.caption("No paper-monitor process history is available yet. Start the monitor from Settings.")
else:
    st.caption("Observable worker events: lifecycle, session checks, risk controls, errors, and submitted paper orders.")
    for index, event in enumerate(paper_history):
        kind = str(event.get("kind", "event")).replace("_", " ").title()
        timestamp = str(event.get("timestamp", "")).replace("T", " ").replace("+00:00", " UTC")
        message = str(event.get("message", ""))
        with st.expander(f"{kind} · {timestamp} · {message}", expanded=index == 0):
            if event.get("details") is not None:
                _render_details(event["details"])

st.divider()
st.subheader("Agent activity", anchor=False)

history = list(reversed(st.session_state.get("activity_history", [])))
col_count, col_clear = st.columns([4, 1])
with col_count:
    st.metric("Recorded events", len(history))
with col_clear:
    if st.button("Clear history", icon=":material/delete_sweep:", disabled=not history):
        st.session_state.activity_history = []
        st.rerun()

if not history:
    st.caption("No activity recorded yet. Start a request from Agent chat.")
else:
    for index, event in enumerate(history):
        kind = str(event.get("kind", "event")).replace("_", " ").title()
        timestamp = str(event.get("timestamp", "")).replace("T", " ").replace("+00:00", " UTC")
        with st.expander(f"{kind} · {timestamp} · {event.get('summary', '')}", expanded=index == 0):
            details = event.get("details")
            if details is not None:
                _render_details(details)
