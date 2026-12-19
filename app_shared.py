"""Shared Streamlit session-state and OAuth helpers."""

from __future__ import annotations

import os
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import streamlit as st

from agent import GeminiAgent, TOOL_GROUPS
from agent.mcp_bridge import MCPTool
from agent.core import DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
from app_credentials import CredentialStore, get_or_create_user_id

WORKSPACE_DIR = Path(__file__).resolve().parent / "agent_workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
CREDENTIAL_STORE_DIR = Path(__file__).resolve().parent / "app_data"
CREDENTIAL_STORE_PATH = CREDENTIAL_STORE_DIR / "credentials.sqlite3"
USER_COOKIE_NAME = "nova_browser_id"

APP_NAME = "Nova Agent"
APP_TAGLINE = "A thoughtful AI workspace for real work."

MODEL_OPTIONS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "Custom...",
]

_PLACEHOLDER_MARKERS = ("your-google-", "replace-with-", "xxx", "<paste-", "<your-")


def apply_visual_theme() -> None:
    """Apply the shared visual language used by every page."""
    st.markdown(
        """
        <style>
        :root {
            --nova-ink: #172033;
            --nova-muted: #6b7890;
            --nova-line: rgba(111, 126, 155, .18);
            --nova-blue: #4f6df5;
            --nova-violet: #8b5cf6;
            --nova-mint: #22c7a5;
        }
        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(109, 137, 255, .11), transparent 28rem),
                radial-gradient(circle at 95% 12%, rgba(186, 143, 255, .10), transparent 24rem),
                #f7f9fc;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f1f4ff 0%, #f8f9fd 58%, #f4fbf9 100%);
            border-right: 1px solid var(--nova-line);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
        .nova-sidebar-spacer { min-height: 22vh; }
        .nova-sidebar-status-label { color:var(--nova-muted); font-size:.68rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin:.9rem 0 .35rem; }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
        [data-testid="stSidebar"] [data-testid="stExpander"] { border-color: var(--nova-line); border-radius: .85rem; background: rgba(255,255,255,.42); }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary { color: var(--nova-ink); font-weight: 650; }
        .block-container { max-width: 1420px; padding-top: 2.2rem; padding-bottom: 4rem; }
        .nova-brand { display:flex; align-items:center; gap:.75rem; margin-bottom:1.8rem; }
        .nova-mark {
            display:grid; place-items:center; width:2.65rem; height:2.65rem; border-radius: .9rem;
            color:white; font-weight:800; font-size:1.15rem;
            background: linear-gradient(135deg, var(--nova-blue), var(--nova-violet));
            box-shadow: 0 10px 22px rgba(79,109,245,.26);
        }
        .nova-brand strong { display:block; color:var(--nova-ink); font-size:1.02rem; letter-spacing:-.02em; }
        .nova-brand span { display:block; color:var(--nova-muted); font-size:.72rem; margin-top:.12rem; }
        .nova-hero { padding: 1.15rem 0 .65rem; }
        .nova-eyebrow { color:var(--nova-blue); font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
        .nova-hero h1 { color:var(--nova-ink); font-size:clamp(2rem, 4vw, 3.55rem); line-height:1.02; letter-spacing:-.055em; margin:.55rem 0 .8rem; }
        .nova-hero p { color:var(--nova-muted); max-width:42rem; font-size:1.02rem; line-height:1.65; }
        .nova-card { border:1px solid var(--nova-line); border-radius:1.25rem; background:rgba(255,255,255,.74); box-shadow:0 14px 40px rgba(39,54,86,.055); padding:1.2rem; }
        .nova-card h3 { color:var(--nova-ink); letter-spacing:-.025em; }
        .nova-kicker { color:var(--nova-muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.09em; font-weight:700; }
        .nova-status { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; margin:.65rem 0 1.1rem; }
        .nova-status span { border:1px solid var(--nova-line); border-radius:999px; background:rgba(255,255,255,.72); color:#56647d; font-size:.78rem; padding:.38rem .66rem; }
        .nova-status .live { color:#087f68; border-color:rgba(34,199,165,.28); background:rgba(34,199,165,.08); }
        .nova-status .live:before { content:' '; display:inline-block; width:.42rem; height:.42rem; margin-right:.35rem; border-radius:50%; background:var(--nova-mint); box-shadow:0 0 0 4px rgba(34,199,165,.12); }
        .nova-empty { text-align:center; padding:3.5rem 1rem 2rem; }
        .nova-empty .orb { margin:0 auto 1.1rem; display:grid; place-items:center; width:4.6rem; height:4.6rem; border-radius:1.45rem; color:white; font-size:1.65rem; background:linear-gradient(135deg,#5574f7,#9a67ee); box-shadow:0 18px 34px rgba(91,105,239,.25); }
        .nova-empty h2 { color:var(--nova-ink); letter-spacing:-.035em; margin-bottom:.35rem; }
        .nova-empty p { color:var(--nova-muted); max-width:34rem; margin:0 auto; }
        [data-testid="stChatMessage"] { border:1px solid var(--nova-line); border-radius:1.15rem; margin:.75rem 0; background:rgba(255,255,255,.68); }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { line-height:1.7; }
        div[data-testid="stMetric"] { background:rgba(255,255,255,.68); border:1px solid var(--nova-line); border-radius:1rem; padding:.85rem 1rem; }
        div[data-testid="stMetricLabel"] { color:var(--nova-muted); }
        .stButton > button {
            border-radius:.75rem;
            font-weight:600;
            transition:transform .16s ease, box-shadow .16s ease;
            box-shadow:0 3px 10px rgba(39,54,86,.07);
        }
        .stButton > button:hover {
            transform:translateY(-1px);
            box-shadow:0 8px 18px rgba(39,54,86,.12);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius:1.15rem;
            background:rgba(255,255,255,.52);
        }
        [data-testid="stSidebar"] .stButton > button { border-color:var(--nova-line); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand() -> None:
    """Render the compact brand lockup used in the sidebar."""
    st.markdown(
        f"""
        <div class="nova-brand">
            <div class="nova-mark">N</div>
            <div><strong>{APP_NAME}</strong><span>{APP_TAGLINE}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize global Streamlit session state shared across pages."""
    if "credential_user_id" not in st.session_state:
        try:
            cookie_value = st.context.cookies.get(USER_COOKIE_NAME)
        except (AttributeError, RuntimeError):
            cookie_value = None
        user_id, should_set_cookie = get_or_create_user_id(cookie_value)
        st.session_state.credential_user_id = user_id
        st.session_state.set_credential_cookie = should_set_cookie

    credential_store = get_credential_store()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("guest_mode", False)
    st.session_state.setdefault(
        "api_key",
        credential_store.load(st.session_state.credential_user_id, "gemini_api_key")
        or os.getenv("GEMINI_API_KEY", ""),
    )
    st.session_state.setdefault("onboarding_api_key", st.session_state.api_key)
    st.session_state.setdefault(
        "alpaca_api_key",
        credential_store.load(st.session_state.credential_user_id, "alpaca_api_key")
        or os.getenv("ALPACA_API_KEY", ""),
    )
    st.session_state.setdefault(
        "alpaca_secret_key",
        credential_store.load(st.session_state.credential_user_id, "alpaca_secret_key")
        or os.getenv("ALPACA_SECRET_KEY", ""),
    )
    st.session_state.setdefault("google_access_token", os.getenv("GOOGLE_OAUTH_ACCESS_TOKEN", ""))
    st.session_state.setdefault("selected_model_option", os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    st.session_state.setdefault("onboarding_selected_model_option", st.session_state.selected_model_option)
    if st.session_state.selected_model_option not in MODEL_OPTIONS:
        st.session_state.setdefault("custom_model", st.session_state.selected_model_option)
        st.session_state.selected_model_option = "Custom..."
    else:
        st.session_state.setdefault("custom_model", DEFAULT_MODEL)
    st.session_state.setdefault("onboarding_custom_model", st.session_state.custom_model)
    st.session_state.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    st.session_state.setdefault("temperature", 0.2)
    st.session_state.setdefault("max_steps", 8)
    for group_id, meta in TOOL_GROUPS.items():
        default_enabled = bool(meta["default"])
        if group_id == "paper_trading":
            default_enabled = bool(st.session_state.alpaca_api_key and st.session_state.alpaca_secret_key)
        st.session_state.setdefault(f"tool_group_{group_id}", default_enabled)
    st.session_state.setdefault("agent", None)
    st.session_state.setdefault("agent_api_key", None)
    st.session_state.setdefault("activity_history", [])


def record_activity(kind: str, summary: str, details: Any | None = None) -> None:
    """Record an observable agent action for the current browser session.

    This intentionally stores actions and outcomes, not hidden chain-of-thought.
    """
    history = st.session_state.setdefault("activity_history", [])
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "summary": summary,
    }
    if details is not None:
        try:
            json.dumps(details)
            entry["details"] = details
        except (TypeError, ValueError):
            entry["details"] = str(details)
    history.append(entry)
    del history[:-500]


@st.cache_resource
def get_credential_store() -> CredentialStore:
    """Create the encrypted credential store, honoring an optional deployment key."""
    return CredentialStore(
        CREDENTIAL_STORE_PATH,
        encryption_key=os.getenv("CREDENTIAL_STORE_KEY"),
    )


def render_credential_cookie() -> None:
    """Persist only the opaque browser identity in a long-lived cookie."""
    if not st.session_state.get("set_credential_cookie"):
        return
    cookie_value = st.session_state.credential_user_id
    st.html(
        f"""
        <script>
        document.cookie = "nova_browser_id={cookie_value}; Path=/; Max-Age=31536000; SameSite=Strict; Secure";
        </script>
        """,
        unsafe_allow_javascript=True,
    )
    st.session_state.set_credential_cookie = False


def sync_api_key_from_sidebar() -> None:
    """Keep the onboarding copy of the API key aligned with the sidebar."""
    st.session_state.onboarding_api_key = st.session_state.api_key
    get_credential_store().save(
        st.session_state.credential_user_id,
        "gemini_api_key",
        st.session_state.api_key,
    )


def sync_api_key_from_onboarding() -> None:
    """Copy the onboarding API key into the shared session state."""
    st.session_state.api_key = st.session_state.onboarding_api_key
    get_credential_store().save(
        st.session_state.credential_user_id,
        "gemini_api_key",
        st.session_state.onboarding_api_key,
    )


def sync_alpaca_credentials() -> None:
    """Persist the user's Alpaca paper-trading credentials."""
    credential_store = get_credential_store()
    credential_store.save(
        st.session_state.credential_user_id,
        "alpaca_api_key",
        st.session_state.alpaca_api_key,
    )
    credential_store.save(
        st.session_state.credential_user_id,
        "alpaca_secret_key",
        st.session_state.alpaca_secret_key,
    )


def sync_model_from_sidebar() -> None:
    """Keep onboarding model controls aligned with the sidebar."""
    st.session_state.onboarding_selected_model_option = st.session_state.selected_model_option
    st.session_state.onboarding_custom_model = st.session_state.custom_model


def sync_model_from_onboarding() -> None:
    """Copy onboarding model controls into shared session state."""
    st.session_state.selected_model_option = st.session_state.onboarding_selected_model_option
    st.session_state.custom_model = st.session_state.onboarding_custom_model


def active_model() -> str:
    """Return the currently selected Gemini model ID."""
    if st.session_state.selected_model_option == "Custom...":
        return st.session_state.custom_model.strip() or DEFAULT_MODEL
    return st.session_state.selected_model_option


def enabled_tool_groups() -> set[str]:
    """Return the set of enabled tool group IDs."""
    return {
        group_id
        for group_id in TOOL_GROUPS
        if st.session_state.get(f"tool_group_{group_id}", False)
    }


def get_or_update_agent(api_key: str, tools: list[Any], mcp_tools: list[MCPTool] | None = None) -> GeminiAgent:
    """Return the session's GeminiAgent, updating config or rebuilding if key changed."""
    clean_key = api_key.strip()
    agent: GeminiAgent | None = st.session_state.agent
    if agent is None or st.session_state.agent_api_key != clean_key:
        agent = GeminiAgent(
            api_key=clean_key,
            model=active_model(),
            system_prompt=st.session_state.system_prompt,
            tools=tools,
            mcp_tools=mcp_tools or [],
            temperature=st.session_state.temperature,
            max_steps=st.session_state.max_steps,
        )
        st.session_state.agent = agent
        st.session_state.agent_api_key = clean_key
        return agent

    agent.model = active_model()
    agent.system_prompt = st.session_state.system_prompt
    agent.temperature = st.session_state.temperature
    agent.max_steps = st.session_state.max_steps
    agent.set_tools(tools)
    agent.set_mcp_tools(mcp_tools or [])
    return agent


def _is_real_secret(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    return not any(marker in lower for marker in _PLACEHOLDER_MARKERS)


def get_google_oauth_provider() -> str | None:
    """Detect whether Google OAuth is configured in .streamlit/secrets.toml.

    Returns:
        "google" if [auth.google] is configured, "default" if [auth] holds
        the client credentials directly, or None if OAuth is not configured.
    """
    try:
        auth_cfg = st.secrets.get("auth")
    except Exception:
        return None
    if not auth_cfg:
        return None

    google_cfg = auth_cfg.get("google") if hasattr(auth_cfg, "get") else None
    if google_cfg and _is_real_secret(google_cfg.get("client_id")) and _is_real_secret(google_cfg.get("client_secret")):
        return "google"
    if _is_real_secret(auth_cfg.get("client_id")) and _is_real_secret(auth_cfg.get("client_secret")):
        return "default"
    return None


def is_user_logged_in() -> bool:
    """Safely check st.user.is_logged_in even when secrets are not configured."""
    try:
        return bool(getattr(st.user, "is_logged_in", False))
    except Exception:
        return False


def get_google_access_token() -> str | None:
    """Return the Google OAuth access token from st.user.tokens or manual override."""
    if is_user_logged_in():
        try:
            tokens = getattr(st.user, "tokens", None)
            if tokens is not None:
                token = tokens.get("access") if hasattr(tokens, "get") else getattr(tokens, "access", None)
                if isinstance(token, str) and token.strip():
                    return token.strip()
        except Exception:
            pass
    manual = st.session_state.get("google_access_token", "")
    if isinstance(manual, str) and manual.strip():
        return manual.strip()
    return None
