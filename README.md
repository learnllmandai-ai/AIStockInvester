# Gemini Standalone AI Agent

A clean, modular standalone AI agent built with Python, the official `google-genai` SDK, custom sandboxed tools, and a Streamlit web chat UI.

## Features

- **Explicit tool-calling loop (`agent/core.py`)**: Multi-step `GeminiAgent` loop using `google-genai` with `AutomaticFunctionCallingConfig(disable=True)`, live progress events, step limits, and token tracking.
- **Built-in custom tools (`agent/tools.py`)**:
  - **Time & calculator**: IANA timezone lookup (`get_current_time`) and AST-sandboxed math evaluator (`calculate`).
  - **Workspace files**: Sandboxed file listing, reading, and writing inside `agent_workspace/` with path-traversal protection.
  - **Persistent notes**: JSON-backed `save_note` and `recall_notes` tools stored in `agent_workspace/memory.json`.
  - **Google Workspace (`agent/google_workspace.py`)**: `gmail_search_messages`, `gmail_send_message`, `drive_search_files`, `drive_read_file`, `calendar_list_events`, and `calendar_create_event` powered by your Google OAuth access token.
  - **Web page reader** (optional toggle): Fetches public `http`/`https` pages and extracts visible text.
- **Web UI (`app.py`, `app_pages/`)**: Multi-page Streamlit interface with a Google OAuth onboarding page (`app_pages/onboarding.py`) powered by Streamlit OIDC (`st.login` / `st.user`), chat interface (`app_pages/chat.py`) with live tool-execution traces, sidebar controls, suggestion chips, and a workspace & memory inspector.
- **Paper-trading MCP bridge (`agent/mcp_bridge.py`)**: Optional host-side MCP client that discovers Alpaca's tools and exposes them to Nova Agent in paper-only mode. Live trading is disabled by the application.
- **Per-browser credentials**: Gemini and Alpaca paper keys are encrypted in a local SQLite store. A long-lived cookie contains only a random browser identifier, never the API keys.

## Why use Nova?

Nova combines a conversational Gemini agent with practical tools for calculations, time zones, sandboxed workspace files, saved notes, public web pages, Google Workspace, and optional simulated Alpaca trading. Use it as a productivity workspace that can turn requests into researched answers and concrete actions.

## Credential storage

Credentials entered in the UI are encrypted at rest in `app_data/credentials.sqlite3`; the browser cookie stores only an opaque random identifier. The encryption key is generated locally in the same ignored `app_data/` directory on first run. For hosted deployments, set a stable `CREDENTIAL_STORE_KEY` environment variable containing a Fernet key so credentials remain readable across restarts and instances. Keep that key private and back it up separately from the database. Use HTTPS when hosting the app.

## Quick start

1. Copy `.env.example` to `.env` and add your Gemini API key:

   ```bash
   cp .env.example .env
   ```

   (Or enter the API key directly in the web UI sidebar.)

2. *(Optional)* Enable Google OAuth sign-in on the Onboarding page by copying `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and adding your Google Cloud Web OAuth `client_id`, `client_secret` (with redirect URI `http://localhost:8501/oauth2callback`), and a random `cookie_secret`. Without it, you can still use **Continue in guest mode**.

2. Install dependencies (if not already installed):

   ```bash
   pip install -r requirements.txt
   ```

3. Run the web UI:

   ```bash
   streamlit run app.py
   ```

4. *(Optional)* Enable paper trading through Alpaca's official MCP server:

   - Create an Alpaca paper-trading account and paper API keys.
   - Install the optional launcher with `pip install -e ".[alpaca]"` so the app can launch `uvx alpaca-mcp-server`.
   - Enter the paper API key and secret in **Settings**. They are encrypted for this browser.
   - Turn on **Paper trading MCP** in the Nova Agent settings. If using `.env`, set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` there instead.

   The bridge always overrides `ALPACA_PAPER_TRADE` to `true`; it will never pass live mode through this app. Paper trading is simulated and is not investment advice.

### Autonomous paper monitor

The **Autonomous paper monitor** in Settings is a separate, opt-in worker. It is disabled until the user checks the consent box and presses **Start 24/7 paper monitor**. During regular U.S. stock-market hours (9:30 AM–4:00 PM Eastern on weekdays), it checks a built-in diversified liquid-stock universe every 15 seconds and evaluates fresh 1-minute IEX bars with a selective 12/26 EMA trend filter, 50 EMA regime filter, RSI confirmation, above-average volume confirmation, and a 3% paper stop. It buys only when flat and sells existing long positions when momentum or trend breaks. It does not short, use live credentials, or use LLM output or arbitrary web pages to trigger orders.

Defaults are SPY, a $100 maximum order notional, and a $50 daily equity-loss stop. Per-order notional is capped at $1,000 and the daily stop at $5,000. These are paper-account guardrails, not a promise of profit or a substitute for review. The daily stop halts new orders; it does not liquidate positions.

The worker is a separate local process and continues when the browser tab closes, but it requires the computer, network, and app environment to remain available. It does not automatically restart after a reboot or worker crash. A true hosted 24/7 deployment needs a persistent host and process supervisor.

5. Run the test suite:

   ```bash
   pytest
   ```

## Ideas for future improvements

- Add a confirmation step before sending email, creating calendar events, or submitting simulated trades.
- Add conversation export and searchable chat history.
- Add per-tool usage metrics and estimated API costs.
- Add a configurable approval policy for tools that modify external services.

## Adding your own custom tool

Define a typed Python function with a Google-style docstring inside `build_tools()` in `agent/tools.py` (or pass your own list of functions to `GeminiAgent(tools=[...])`), returning a JSON-serializable `dict`:

```python
def lookup_order(order_id: str) -> dict:
    \"\"\"Look up an order status by ID.

    Args:
        order_id: Unique order identifier such as "ORD-1024".

    Returns:
        Dictionary with order status details.
    \"\"\"
    return {"order_id": order_id, "status": "shipped"}
```
