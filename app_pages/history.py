"""Observable activity history for the current browser session."""

from __future__ import annotations

import json

import streamlit as st

from app_shared import APP_NAME, record_activity


def _render_details(details: object) -> None:
    if isinstance(details, (dict, list)):
        st.json(details)
    else:
        st.code(str(details))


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
