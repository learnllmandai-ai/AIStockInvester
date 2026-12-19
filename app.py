"""Multi-page Streamlit entrypoint for the standalone Gemini AI agent."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv() -> bool:
        """Keep the app usable when optional .env support is not installed."""
        return False

from agent import TOOL_GROUPS
from agent.paper_trader import (
    DEFAULT_SYMBOLS,
    read_json,
    request_worker_stop,
    start_worker,
    user_file_paths,
)
from app_shared import (
    MODEL_OPTIONS,
    APP_NAME,
    active_model,
    apply_visual_theme,
    get_google_access_token,
    init_session_state,
    is_user_logged_in,
    render_brand,
    render_credential_cookie,
    record_activity,
    sync_api_key_from_sidebar,
    get_credential_store,
    sync_model_from_sidebar,
    sync_alpaca_credentials,
)

load_dotenv()


def _render_sidebar() -> None:
    with st.sidebar:
        render_brand()
        if is_user_logged_in():
            user_name = getattr(st.user, "name", None) or "Signed in"
            st.caption(f"Signed in as **{user_name}**")
            if st.button("Log out", icon=":material/logout:", width="stretch"):
                st.logout()

        st.markdown('<div class="nova-sidebar-spacer"></div>', unsafe_allow_html=True)
        with st.expander("Settings", expanded=False, icon=":material/settings:"):
            st.markdown('<div class="nova-kicker">Control room</div>', unsafe_allow_html=True)
            st.header("Agent settings", anchor=False)
            st.text_input(
                "Gemini API key",
                type="password",
                key="api_key",
                on_change=sync_api_key_from_sidebar,
                help="Encrypted on the server and linked to this browser using an opaque cookie.",
            )
            st.text_input(
                "Alpaca paper API key",
                type="password",
                key="alpaca_api_key",
                on_change=sync_alpaca_credentials,
                help="Paper-trading credentials are encrypted on the server, not stored in the cookie.",
            )
            st.text_input(
                "Alpaca paper secret key",
                type="password",
                key="alpaca_secret_key",
                on_change=sync_alpaca_credentials,
            )
            st.caption("Use Alpaca paper-account keys only. Live trading is disabled.")

            st.selectbox("Model", MODEL_OPTIONS, key="selected_model_option", on_change=sync_model_from_sidebar)
            if st.session_state.selected_model_option == "Custom...":
                st.text_input("Custom model ID", key="custom_model", on_change=sync_model_from_sidebar)

            st.markdown("**Enabled tools**")
            for group_id, meta in TOOL_GROUPS.items():
                st.checkbox(
                    meta["label"],
                    key=f"tool_group_{group_id}",
                    help=meta["description"],
                )

            with st.expander("Behavior settings", icon=":material/tune:"):
                st.text_area("System prompt", key="system_prompt", height=130)
                st.slider("Temperature", min_value=0.0, max_value=1.5, step=0.1, key="temperature")
                st.number_input("Max tool steps", min_value=1, max_value=20, step=1, key="max_steps")
                st.text_input(
                    "Google Workspace OAuth token (optional)",
                    type="password",
                    key="google_access_token",
                    help="Auto-filled from Google sign-in when expose_tokens includes 'access', or paste an OAuth token manually.",
                )

            _render_paper_trader_controls()

            if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch"):
                st.session_state.messages = []
                st.session_state.pending_prompt = None
                if st.session_state.agent is not None:
                    st.session_state.agent.reset()
                st.rerun()

        st.markdown('<div class="nova-sidebar-status-label">Live status</div>', unsafe_allow_html=True)
        with st.container(horizontal=True, gap="small"):
            if is_user_logged_in():
                st.badge(getattr(st.user, "name", None) or "Google user", icon=":material/person:", color="green")
            else:
                st.badge("Guest session", icon=":material/person:", color="gray")
            st.badge(
                "API key ready" if st.session_state.api_key.strip() else "API key needed",
                icon=":material/check:" if st.session_state.api_key.strip() else ":material/key:",
                color="green" if st.session_state.api_key.strip() else "orange",
            )
            if get_google_access_token():
                st.badge("Workspace OAuth ready", icon=":material/mail:", color="green")
            st.badge(active_model(), icon=":material/neurology:", color="blue")
            tool_count = st.session_state.get("active_tool_count", 0)
            if tool_count:
                st.badge(f"{tool_count} tools active", icon=":material/build:", color="gray")

        st.space("small")
        st.caption("Nova Agent · Local session")


def _render_paper_trader_controls() -> None:
    user_id = st.session_state.credential_user_id
    config_path, status_path, _ = user_file_paths(user_id)

    try:
        saved_config = read_json(config_path)
        status = read_json(status_path)
    except (OSError, ValueError) as exc:
        st.error(f"Could not read paper monitor state: {exc}")
        return

    st.session_state.setdefault(
        "paper_trader_max_order",
        float(saved_config.get("max_order_notional", 100.0)),
    )
    st.session_state.setdefault(
        "paper_trader_daily_loss",
        float(saved_config.get("max_daily_loss", 50.0)),
    )
    st.session_state.setdefault("paper_trader_consent", False)

    with st.expander("Autonomous paper monitor", icon=":material/monitoring:"):
        st.warning(
            "Simulation only. Uses a selective 1-minute trend/momentum strategy on Alpaca IEX data. "
            "It is not investment advice and does not guarantee results.",
            icon=":material/science:",
        )
        st.caption(
            "The separate worker checks a diversified liquid-stock universe every 15 seconds during regular "
            "U.S. stock-market hours and acts only when a fresh 1-minute bar confirms the 12/26 EMA trend, "
            "50 EMA regime, RSI, "
            "and volume before entries, uses a 3% paper stop, avoids short sales, caps each paper order at "
            "$1,000 maximum, and pauses for the day at the configured loss limit. The computer "
            "must stay on and connected."
        )
        with st.form("paper_trader_start_form"):
            st.caption("Universe: Nova's built-in diversified liquid-stock watchlist.")
            st.number_input(
                "Maximum paper order value (USD)",
                min_value=1.0,
                max_value=1000.0,
                step=25.0,
                key="paper_trader_max_order",
            )
            st.number_input(
                "Daily paper loss limit (USD)",
                min_value=1.0,
                max_value=5000.0,
                step=10.0,
                key="paper_trader_daily_loss",
            )
            st.checkbox(
                "I approve autonomous paper orders and have rotated any keys exposed in chat.",
                key="paper_trader_consent",
            )
            credentials_ready = bool(
                st.session_state.alpaca_api_key.strip()
                and st.session_state.alpaca_secret_key.strip()
            )
            if not credentials_ready:
                st.caption("⚠️ Alpaca paper API key and secret key are required under **Settings** above.")

            start_requested = st.form_submit_button(
                "Start 24/7 paper monitor",
                type="primary",
            )

        if start_requested:
            if not st.session_state.paper_trader_consent:
                st.error("You must check the consent box before starting the paper monitor.")
            elif not credentials_ready:
                st.error("Please enter your Alpaca paper API key and secret key under Settings above.")
            else:
                try:
                    store = get_credential_store()
                    store.save(user_id, "alpaca_api_key", st.session_state.alpaca_api_key)
                    store.save(user_id, "alpaca_secret_key", st.session_state.alpaca_secret_key)
                    pid = start_worker(
                        user_id,
                        DEFAULT_SYMBOLS,
                        float(st.session_state.paper_trader_max_order),
                        float(st.session_state.paper_trader_daily_loss),
                        consent_confirmed=st.session_state.paper_trader_consent,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    st.error(f"Could not start the paper monitor: {exc}")
                else:
                    st.success(f"Paper monitor started (process {pid}).")

        if status:
            state = status.get("state", "unknown")
            message = status.get("message", "No status message.")
            if state == "error":
                st.error(message)
            elif state == "risk_halt":
                st.warning(message)
            elif state == "watching":
                st.success(message)
            else:
                st.info(f"{state.title()}: {message}")
            if status.get("heartbeat"):
                st.caption(f"Last worker update: {status['heartbeat']}")
        else:
            st.caption("No paper monitor has been started for this browser.")

        if st.button(
            "Stop paper monitor",
            key="stop_paper_monitor",
            disabled=not saved_config.get("active", False),
        ):
            request_worker_stop(user_id)
            record_activity("paper_monitor", "Stop requested for the paper monitor.")
            st.info("Stop requested. The worker will exit before its next polling cycle.")


@st.dialog("What can Nova do?", width="large")
def _show_help() -> None:
    readme_path = Path(__file__).with_name("README.md")
    st.markdown(readme_path.read_text(encoding="utf-8"))


def _render_help_button() -> None:
    with st.bottom:
        with st.container(horizontal=True, horizontal_alignment="right"):
            if st.button(
                "Help",
                icon=":material/help:",
                key="help_readme",
                type="secondary",
            ):
                _show_help()


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=":material/smart_toy:",
        layout="wide",
    )
    apply_visual_theme()
    init_session_state()
    render_credential_cookie()

    onboarding_page = st.Page(
        "app_pages/onboarding.py",
        title="Onboarding",
        icon=":material/passkey:",
        default=not is_user_logged_in() and not st.session_state.guest_mode,
    )
    chat_page = st.Page(
        "app_pages/chat.py",
        title="Agent chat",
        icon=":material/chat:",
        default=is_user_logged_in() or st.session_state.guest_mode,
    )
    history_page = st.Page(
        "app_pages/history.py",
        title="Activity history",
        icon=":material/history:",
    )

    page = st.navigation([onboarding_page, chat_page, history_page], position="top")
    _render_sidebar()
    _render_help_button()
    page.run()


if __name__ == "__main__":
    main()
