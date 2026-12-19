"""Agent chat and workspace inspector page."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from agent import AgentEvent, ToolStep, build_tools
from agent.mcp_bridge import build_paper_trading_mcp_tools
from agent.tools import MEMORY_FILENAME
from app_shared import (
    APP_NAME,
    APP_TAGLINE,
    WORKSPACE_DIR,
    enabled_tool_groups,
    get_google_access_token,
    get_or_update_agent,
    record_activity,
)

SUGGESTIONS: dict[str, str] = {
    ":blue[:material/calculate:] Solve & check math": (
        "Compute the compound interest on $5,000 at 6.5% annual interest "
        "compounded monthly for 8 years, and round to 2 decimal places."
    ),
    ":green[:material/schedule:] Time across timezones": (
        "What is the current date and time in UTC, America/New_York, and Asia/Kolkata?"
    ),
    ":violet[:material/folder:] Create a workspace note": (
        "Write a short project checklist to checklist.md in the workspace and save "
        "my preferred stack (Python + Gemini) in persistent notes."
    ),
}


def _render_tool_steps(steps: list[ToolStep]) -> None:
    if not steps:
        return
    with st.expander(f"Tool calls ({len(steps)})", icon=":material/build:"):
        for idx, step in enumerate(steps, start=1):
            st.markdown(f"**{idx}. `{step.name}`**")
            cols = st.columns(2)
            with cols[0]:
                st.caption("Arguments")
                st.json(step.args)
            with cols[1]:
                st.caption("Result")
                st.json(step.result)


def _render_workspace_view() -> None:
    st.subheader("Agent workspace", anchor=False)
    st.caption(f"Sandboxed directory: `{WORKSPACE_DIR}`")

    col_files, col_memory = st.columns(2)

    with col_files:
        with st.container(border=True):
            st.markdown("**:material/folder_open: Workspace files**")
            files = sorted(
                (p for p in WORKSPACE_DIR.rglob("*") if p.is_file() and p.name != MEMORY_FILENAME),
                key=lambda p: p.relative_to(WORKSPACE_DIR).as_posix().lower(),
            )
            if not files:
                st.caption("No workspace files created yet.")
            else:
                rel_paths = [p.relative_to(WORKSPACE_DIR).as_posix() for p in files]
                selected = st.selectbox("Inspect file", rel_paths, label_visibility="collapsed")
                target = WORKSPACE_DIR / selected
                st.caption(f"{target.stat().st_size} bytes")
                try:
                    content = target.read_text(encoding="utf-8")
                    st.code(content[:10_000], language="markdown" if selected.endswith(".md") else None)
                except UnicodeDecodeError:
                    st.caption("Binary file preview is not supported.")

    with col_memory:
        with st.container(border=True):
            st.markdown("**:material/psychology: Persistent notes**")
            memory_file = WORKSPACE_DIR / MEMORY_FILENAME
            if not memory_file.exists():
                st.caption("No notes saved yet. Ask the agent to remember something.")
            else:
                try:
                    notes = json.loads(memory_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    notes = {}
                if not notes:
                    st.caption("No notes saved yet.")
                else:
                    rows = [
                        {
                            "Key": k,
                            "Value": v.get("value", "") if isinstance(v, dict) else str(v),
                            "Updated": v.get("updated_at", "") if isinstance(v, dict) else "",
                        }
                        for k, v in notes.items()
                    ]
                    st.dataframe(rows, hide_index=True, width="stretch")


def _run_prompt(prompt: str, api_key: str, tools: list[Any], mcp_tools: list[Any]) -> None:
    record_activity("user_request", "User submitted a request.", {"prompt": prompt})
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not api_key.strip():
            error_msg = "Enter your Gemini API key in the sidebar to run the agent."
            st.error(error_msg, icon=":material/key:")
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            return

        agent = get_or_update_agent(api_key, tools, mcp_tools)
        agent.system_prompt = (
            f"{agent.system_prompt}\n\n"
            "Integration status for this turn:\n"
            f"- Alpaca paper-trading MCP: {st.session_state.get('mcp_status', 'not checked')}\n"
            "Use only tools actually provided for this turn. If an integration is not "
            "connected or a tool call fails, describe that specific status without "
            "claiming to have accessed the account."
        )
        status_box = st.status("Running agent loop...", expanded=True)

        def on_event(event: AgentEvent) -> None:
            if event.kind == "model_step":
                status_box.write(f":material/neurology: Step {event.step}: reasoning...")
                record_activity(
                    "model_step",
                    f"Agent completed model step {event.step}.",
                    {"step": event.step},
                )
            elif event.kind == "tool_call":
                args_preview = json.dumps(event.payload.get("args", {}), ensure_ascii=False)
                status_box.write(f":material/build: Calling `{event.tool_name}` with `{args_preview}`")
                record_activity(
                    "tool_call",
                    f"Called tool `{event.tool_name}`.",
                    {"tool": event.tool_name, "args": event.payload.get("args", {})},
                )
            elif event.kind == "tool_result":
                result_data = event.payload.get("result", {})
                badge = ":material/error:" if "error" in result_data else ":material/check_circle:"
                status_box.write(f"{badge} `{event.tool_name}` finished")
                record_activity(
                    "tool_result",
                    f"Tool `{event.tool_name}` returned a result.",
                    {"tool": event.tool_name, "result": result_data},
                )

        try:
            result = agent.run_turn(prompt, on_event=on_event)
            status_label = (
                f"Completed in {result.iterations} step(s)"
                + (f" using {len(result.steps)} tool call(s)" if result.steps else "")
            )
            status_box.update(label=status_label, state="complete", expanded=False)
            record_activity(
                "agent_complete",
                "Agent completed the request.",
                {"iterations": result.iterations, "tool_calls": len(result.steps)},
            )
        except Exception as exc:
            status_box.update(label="Agent execution failed", state="error", expanded=True)
            error_text = f"Gemini API error: {exc}"
            st.error(error_text, icon=":material/error:")
            st.session_state.messages.append({"role": "assistant", "content": error_text})
            record_activity("error", "Agent execution failed.", {"error": str(exc)})
            return

        _render_tool_steps(result.steps)
        st.markdown(result.text)
        meta_parts = [f"{result.iterations} model step(s)"]
        if result.total_tokens is not None:
            meta_parts.append(f"{result.total_tokens:,} tokens")
        st.caption(" · ".join(meta_parts))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.text,
                "steps": result.steps,
                "meta": " · ".join(meta_parts),
            }
        )


def render() -> None:
    api_key = st.session_state.api_key
    tools = build_tools(
        WORKSPACE_DIR,
        enabled_groups=enabled_tool_groups(),
        google_token_provider=get_google_access_token,
    )
    mcp_tools: list[Any] = []
    if "paper_trading" in enabled_tool_groups():
        mcp_tools, mcp_error = build_paper_trading_mcp_tools(
            api_key=st.session_state.alpaca_api_key,
            secret_key=st.session_state.alpaca_secret_key,
        )
        st.session_state.mcp_status = mcp_error or f"{len(mcp_tools)} Alpaca paper tools connected"
        if mcp_error:
            st.warning(mcp_error, icon=":material/account_balance:")
        else:
            st.success(st.session_state.mcp_status, icon=":material/check_circle:")
    else:
        st.session_state.mcp_status = "Paper trading MCP disabled"
        st.info(
            "Alpaca paper tools are off. Enable **Paper trading MCP** in Settings to connect.",
            icon=":material/account_balance:",
        )
    st.session_state.active_tool_count = len(tools) + len(mcp_tools)

    st.markdown(
        f"""
        <div class="nova-hero">
            <div class="nova-eyebrow">{APP_NAME} / live workspace</div>
            <h1>Think out loud.<br>Build something useful.</h1>
            <p>{APP_TAGLINE} Ask a question, delegate a task, or let the agent work across your connected tools.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.space("small")

    view = st.segmented_control(
        "View",
        ["Chat", "Workspace & memory"],
        default="Chat",
        label_visibility="collapsed",
    )

    if view == "Workspace & memory":
        _render_workspace_view()
        return

    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            """
            <div class="nova-empty">
                <div class="orb">✦</div>
                <h2>Your next good idea starts here.</h2>
                <p>Choose a launchpad below or describe what you want to accomplish. Nova can reason, calculate, browse, and organize your workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        chosen = st.pills("Suggestions", list(SUGGESTIONS.keys()), label_visibility="collapsed")
        if chosen:
            st.session_state.pending_prompt = SUGGESTIONS[chosen]
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("steps"):
                _render_tool_steps(msg["steps"])
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _run_prompt(queued, api_key, tools, mcp_tools)

    if prompt := st.chat_input("Ask the agent to reason, calculate, or use workspace tools..."):
        _run_prompt(prompt, api_key, tools, mcp_tools)


render()
