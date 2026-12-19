"""Google OAuth onboarding page for the Gemini AI agent."""

from __future__ import annotations

import secrets

import streamlit as st

from agent import TOOL_GROUPS
from app_shared import (
    APP_NAME,
    APP_TAGLINE,
    MODEL_OPTIONS,
    active_model,
    get_google_oauth_provider,
    is_user_logged_in,
    sync_api_key_from_onboarding,
    sync_model_from_onboarding,
)

_SAMPLE_SECRETS = """[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "<paste-random-secret>"
expose_tokens = ["id", "access"]

[auth.google]
client_id = "<your-client-id>.apps.googleusercontent.com"
client_secret = "<your-client-secret>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
client_kwargs = { "scope" = "openid profile email https://www.googleapis.com/auth/gmail.modify https://www.googleapis.com/auth/drive.readonly https://www.googleapis.com/auth/calendar.events" }
"""


def _render_oauth_setup_guide() -> None:
    st.warning(
        "Google OAuth credentials are not configured yet in `.streamlit/secrets.toml`.",
        icon=":material/passkey:",
    )
    st.markdown(
        """
1. In [Google Cloud Console](https://console.cloud.google.com/apis/credentials), create an **OAuth client ID** (**Web application**).
2. Add `http://localhost:8501/oauth2callback` under **Authorized redirect URIs**.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your credentials:
"""
    )
    st.code(_SAMPLE_SECRETS, language="toml")

    with st.expander("Generate a cookie secret", icon=":material/key:"):
        if st.button("Generate random cookie_secret", icon=":material/refresh:"):
            st.session_state.generated_cookie_secret = secrets.token_urlsafe(32)
        if generated := st.session_state.get("generated_cookie_secret"):
            st.code(generated, language="text")


def render() -> None:
    st.markdown(
        f"""
        <div class="nova-hero">
            <div class="nova-eyebrow">Personal AI command center</div>
            <h1>Make space for<br>better thinking.</h1>
            <p>{APP_TAGLINE} Connect your tools, shape the agent’s behavior, and turn a blank page into momentum.</p>
        </div>
        <div class="nova-status"><span class="live">System ready</span><span>Private by default</span><span>Tool-aware</span></div>
        """,
        unsafe_allow_html=True,
    )

    oauth_provider = get_google_oauth_provider()
    logged_in = is_user_logged_in()

    col_auth, col_info = st.columns([3, 2])

    with col_auth:
        with st.container(border=True):
            if logged_in:
                user_name = getattr(st.user, "name", None) or "Google user"
                user_email = getattr(st.user, "email", None)
                user_picture = getattr(st.user, "picture", None)

                header_cols = st.columns([1, 5], vertical_alignment="center")
                with header_cols[0]:
                    if user_picture:
                        st.image(user_picture, width=56)
                    else:
                        st.markdown(":material/account_circle:")
                with header_cols[1]:
                    st.subheader(f"Signed in as {user_name}", anchor=False)
                    if user_email:
                        st.caption(user_email)
                st.badge("Google OAuth active", icon=":material/verified_user:", color="green")

                st.space("small")
                st.text_input(
                    "Gemini API key",
                    type="password",
                    key="onboarding_api_key",
                    on_change=sync_api_key_from_onboarding,
                    help="Used to call the Gemini API during chat.",
                )
                st.selectbox(
                    "Default model",
                    MODEL_OPTIONS,
                    key="onboarding_selected_model_option",
                    on_change=sync_model_from_onboarding,
                )
                if st.session_state.onboarding_selected_model_option == "Custom...":
                    st.text_input(
                        "Custom model ID",
                        key="onboarding_custom_model",
                        on_change=sync_model_from_onboarding,
                    )

                with st.container(horizontal=True):
                    if st.button(
                        "Open agent chat",
                        type="primary",
                        icon=":material/chat:",
                    ):
                        st.switch_page("app_pages/chat.py")
                    if st.button("Log out", icon=":material/logout:"):
                        st.logout()

            elif oauth_provider is not None:
                st.markdown('<div class="nova-kicker">Your secure entry point</div>', unsafe_allow_html=True)
                st.subheader("Sign in with Google", anchor=False)
                st.write(
                    "Authenticate with your Google account to unlock your agent workspace "
                    "and personalized session."
                )
                st.badge("OAuth configured", icon=":material/check_circle:", color="blue")
                st.space("small")

                with st.container(horizontal=True):
                    if st.button(
                        "Continue with Google",
                        type="primary",
                        icon=":material/login:",
                    ):
                        if oauth_provider == "google":
                            st.login("google")
                        else:
                            st.login()
                    if st.button("Skip for now", icon=":material/arrow_forward:"):
                        st.session_state.guest_mode = True
                        st.switch_page("app_pages/chat.py")

            else:
                st.markdown('<div class="nova-kicker">One-time setup</div>', unsafe_allow_html=True)
                st.subheader("Connect your workspace", anchor=False)
                _render_oauth_setup_guide()
                st.space("small")
                if st.button(
                    "Continue in guest mode",
                    type="primary",
                    icon=":material/arrow_forward:",
                ):
                    st.session_state.guest_mode = True
                    st.switch_page("app_pages/chat.py")

    with col_info:
        with st.container(border=True):
            st.markdown('<div class="nova-kicker">At a glance</div>', unsafe_allow_html=True)
            st.subheader("Session checklist", anchor=False)
            st.markdown(
                f"- **Auth**: {'Signed in' if logged_in else ('OAuth ready' if oauth_provider else 'Guest mode / OAuth pending')}\n"
                f"- **Model**: `{active_model()}`\n"
                f"- **Gemini API key**: {'Ready' if st.session_state.api_key.strip() else 'Enter in sidebar or on the left'}"
            )

        with st.container(border=True):
            st.markdown('<div class="nova-kicker">Capabilities</div>', unsafe_allow_html=True)
            st.subheader("Built-in agent tools", anchor=False)
            icons = {
                "utility": ":material/calculate:",
                "workspace": ":material/folder:",
                "memory": ":material/psychology:",
                "web": ":material/public:",
                "google_workspace": ":material/mail:",
            }
            for gid, meta in TOOL_GROUPS.items():
                st.markdown(f"{icons.get(gid, ':material/build:')} **{meta['label']}** — {meta['description']}")


render()
