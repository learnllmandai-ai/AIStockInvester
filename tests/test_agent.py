"""Unit tests for custom tools and the GeminiAgent tool-calling loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types
import httpx
import pytest

from agent import AgentEvent, GeminiAgent, TOOL_GROUPS, build_google_workspace_tools, build_tools


def _tool_map(workspace: Path, enabled_groups: set[str] | None = None) -> dict[str, Any]:
    return {fn.__name__: fn for fn in build_tools(workspace, enabled_groups=enabled_groups)}


def test_calculator_valid_and_unsafe_inputs(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path, {"utility"})
    calc = tools["calculate"]

    assert calc("2 + 3 * 4")["result"] == 14
    assert calc("sqrt(144) + 2**3")["result"] == 20
    assert calc("round(pi, 2)")["result"] == 3.14

    bad_import = calc("__import__('os').system('echo hi')")
    assert "error" in bad_import

    div_zero = calc("10 / 0")
    assert "error" in div_zero


def test_timezone_tool(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path, {"utility"})
    get_time = tools["get_current_time"]

    utc_res = get_time("UTC")
    assert utc_res["timezone"] == "UTC"
    assert "iso" in utc_res

    bad_res = get_time("Mars/Olympus_Mons")
    assert "error" in bad_res


def test_workspace_tools_and_traversal_guard(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path, {"workspace"})
    write_file = tools["write_workspace_file"]
    read_file = tools["read_workspace_file"]
    list_files = tools["list_workspace_files"]

    write_res = write_file("notes/todo.txt", "build agent")
    assert write_res["status"] == "written"

    read_res = read_file("notes/todo.txt")
    assert read_res["content"] == "build agent"

    listing = list_files("notes")
    assert listing["files"][0]["name"] == "todo.txt"

    traversal = read_file("../secret.txt")
    assert "Access denied" in traversal["error"]

    traversal_write = write_file("../../escape.txt", "nope")
    assert "Access denied" in traversal_write["error"]


def test_memory_tools_roundtrip(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path, {"memory"})
    save_note = tools["save_note"]
    recall_notes = tools["recall_notes"]

    saved = save_note("language", "Python 3.13")
    assert saved["status"] == "saved"

    all_notes = recall_notes("")
    assert all_notes["count"] == 1
    assert all_notes["notes"]["language"]["value"] == "Python 3.13"

    filtered = recall_notes("python")
    assert filtered["count"] == 1

    missed = recall_notes("rust")
    assert missed["count"] == 0


def test_web_tool_rejects_non_http_urls(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path, {"web"})
    fetch = tools["fetch_webpage"]
    res = fetch("file:///etc/passwd")
    assert "error" in res


@dataclass
class _FakeResponse:
    text: str | None
    function_calls: list[Any]
    candidates: list[Any]
    usage_metadata: Any


class _FakeModels:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: list[Any], config: Any) -> _FakeResponse:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.models = _FakeModels(responses)


def test_agent_multi_step_tool_loop(tmp_path: Path) -> None:
    tools = build_tools(tmp_path, enabled_groups={"utility", "workspace"})

    step1_call = SimpleNamespace(name="calculate", args={"expression": "6 * 7"})
    step2_call = SimpleNamespace(
        name="write_workspace_file",
        args={"relative_path": "answer.txt", "content": "42"},
    )

    responses = [
        _FakeResponse(
            text=None,
            function_calls=[step1_call],
            candidates=[
                SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_function_call(name="calculate", args={"expression": "6 * 7"})],
                    )
                )
            ],
            usage_metadata=SimpleNamespace(total_token_count=100),
        ),
        _FakeResponse(
            text=None,
            function_calls=[step2_call],
            candidates=[
                SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="write_workspace_file",
                                args={"relative_path": "answer.txt", "content": "42"},
                            )
                        ],
                    )
                )
            ],
            usage_metadata=SimpleNamespace(total_token_count=120),
        ),
        _FakeResponse(
            text="I calculated 42 and saved it to answer.txt.",
            function_calls=[],
            candidates=[
                SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="I calculated 42 and saved it to answer.txt.")],
                    )
                )
            ],
            usage_metadata=SimpleNamespace(total_token_count=80),
        ),
    ]

    client = _FakeClient(responses)
    agent = GeminiAgent(client=client, tools=tools, max_steps=5)
    events: list[AgentEvent] = []

    result = agent.run_turn("Compute 6 * 7 and save it to answer.txt", on_event=events.append)

    assert result.text == "I calculated 42 and saved it to answer.txt."
    assert result.iterations == 3
    assert result.total_tokens == 300
    assert result.hit_step_limit is False
    assert [s.name for s in result.steps] == ["calculate", "write_workspace_file"]
    assert result.steps[0].result["result"] == 42
    assert (tmp_path / "answer.txt").read_text(encoding="utf-8") == "42"
    assert [e.kind for e in events] == [
        "model_step",
        "tool_call",
        "tool_result",
        "model_step",
        "tool_call",
        "tool_result",
        "model_step",
    ]


def test_agent_unknown_tool_and_step_limit(tmp_path: Path) -> None:
    bad_call = SimpleNamespace(name="nonexistent_tool", args={})
    resp = _FakeResponse(
        text=None,
        function_calls=[bad_call],
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_function_call(name="nonexistent_tool", args={})],
                )
            )
        ],
        usage_metadata=None,
    )
    client = _FakeClient([resp, resp])
    agent = GeminiAgent(client=client, tools=[], max_steps=2)

    result = agent.run_turn("Trigger unknown tool")
    assert result.hit_step_limit is True
    assert result.iterations == 2
    assert "Unknown tool" in result.steps[0].result["error"]


def test_agent_requires_api_key_without_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        GeminiAgent()


def test_all_tools_generate_valid_gemini_schemas(tmp_path: Path) -> None:
    tools = build_tools(tmp_path, enabled_groups=set(TOOL_GROUPS.keys()))
    client = genai_dummy_client()
    for tool_fn in tools:
        decl = types.FunctionDeclaration.from_callable(client=client, callable=tool_fn)
        assert decl.name == tool_fn.__name__


def genai_dummy_client() -> Any:
    return SimpleNamespace(vertexai=False)


def test_streamlit_onboarding_and_chat_pages_render() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py").run(timeout=15)
    assert not at.exception
    assert any(element.value == "Sign in with Google" for element in at.subheader)

    # Clicking "Continue in guest mode" or "Skip for now" navigates to the chat page.
    skip_buttons = [
        b
        for b in at.button
        if "guest" in b.label.lower() or "skip" in b.label.lower()
    ]
    assert skip_buttons, "Expected guest/skip button on onboarding page"
    skip_buttons[0].click().run(timeout=15)
    assert not at.exception
    assert any("live workspace" in element.value for element in at.markdown)

    help_button = next(button for button in at.button if button.label == "Help")
    help_button.click().run(timeout=15)
    assert not at.exception
    assert any("Gemini Standalone AI Agent" in element.value for element in at.markdown)


def test_google_workspace_tools_require_token() -> None:
    tools = {fn.__name__: fn for fn in build_google_workspace_tools(lambda: None)}
    for name in (
        "gmail_search_messages",
        "gmail_send_message",
        "drive_search_files",
        "drive_read_file",
        "calendar_list_events",
        "calendar_create_event",
    ):
        res = tools[name]() if name in {"gmail_search_messages", "drive_search_files", "calendar_list_events"} else (
            tools[name]("id1") if name == "drive_read_file" else (
                tools[name]("a@b.com", "hi", "body") if name == "gmail_send_message" else tools[name]("Sync", "2026-12-15T10:00:00Z", "2026-12-15T11:00:00Z")
            )
        )
        assert "access token is not available" in res["error"]


def test_paper_trading_mcp_uses_python_scripts_path_and_forces_paper_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sysconfig

    from agent import mcp_bridge

    captured: dict[str, Any] = {}
    fake_tool = object()

    def fake_discover(self: Any) -> list[Any]:
        captured["command"] = self.command
        captured["env"] = self.env
        return [fake_tool]

    monkeypatch.setattr(mcp_bridge.MCPBridge, "discover", fake_discover)
    tools, error = mcp_bridge.build_paper_trading_mcp_tools("paper-key", "paper-secret")

    assert error is None
    assert tools == [fake_tool]
    assert captured["command"] == "uvx"
    assert sysconfig.get_path("scripts") in captured["env"]["PATH"].split(os.pathsep)
    assert captured["env"]["ALPACA_PAPER_TRADE"] == "true"
    assert captured["env"]["ALPACA_API_KEY"] == "paper-key"
    assert captured["env"]["ALPACA_SECRET_KEY"] == "paper-secret"


def test_paper_trading_mcp_reports_empty_tool_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent import mcp_bridge

    monkeypatch.setattr(mcp_bridge.MCPBridge, "discover", lambda self: [])
    tools, error = mcp_bridge.build_paper_trading_mcp_tools("paper-key", "paper-secret")

    assert tools == []
    assert error is not None
    assert "exposed no tools" in error


def test_google_workspace_tools_gmail_drive_calendar_mocked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer ya29.test-token"
        url = str(request.url)

        if request.method == "GET" and url.endswith("/users/me/messages?q=in%3Ainbox&maxResults=5"):
            return httpx.Response(200, json={"messages": [{"id": "m1"}]})
        if request.method == "GET" and "/users/me/messages/m1" in url:
            return httpx.Response(
                200,
                json={
                    "id": "m1",
                    "threadId": "t1",
                    "snippet": "Hello world",
                    "payload": {
                        "headers": [
                            {"name": "Subject", "value": "Project update"},
                            {"name": "From", "value": "alice@example.com"},
                            {"name": "Date", "value": "Tue, 15 Dec 2026 09:00:00 +0000"},
                        ]
                    },
                },
            )
        if request.method == "POST" and url.endswith("/users/me/messages/send"):
            return httpx.Response(200, json={"id": "m2", "threadId": "t2"})
        if request.method == "GET" and "/drive/v3/files?" in url:
            return httpx.Response(
                200,
                json={"files": [{"id": "f1", "name": "Roadmap", "mimeType": "application/vnd.google-apps.document"}]},
            )
        if request.method == "GET" and url.endswith("/drive/v3/files/f1?fields=id%2Cname%2CmimeType"):
            return httpx.Response(
                200,
                json={"id": "f1", "name": "Roadmap", "mimeType": "application/vnd.google-apps.document"},
            )
        if request.method == "GET" and "/drive/v3/files/f1/export" in url:
            return httpx.Response(200, text="Q1 milestones")
        if request.method == "GET" and "/calendar/v3/calendars/primary/events?" in url:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "e1",
                            "summary": "Standup",
                            "start": {"dateTime": "2026-12-15T15:00:00Z"},
                            "end": {"dateTime": "2026-12-15T15:30:00Z"},
                        }
                    ]
                },
            )
        if request.method == "POST" and url.endswith("/calendar/v3/calendars/primary/events"):
            return httpx.Response(
                200,
                json={"id": "e2", "summary": "Demo", "htmlLink": "https://calendar.google.com/event?eid=e2"},
            )
        return httpx.Response(404, json={"error": {"message": f"Unhandled {request.method} {url}"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tools = {fn.__name__: fn for fn in build_google_workspace_tools(lambda: "ya29.test-token", http_client=client)}

    inbox = tools["gmail_search_messages"]("in:inbox", 5)
    assert inbox["count"] == 1
    assert inbox["messages"][0]["subject"] == "Project update"

    sent = tools["gmail_send_message"]("bob@example.com", "Hi", "Body")
    assert sent["status"] == "sent"
    assert sent["id"] == "m2"

    files = tools["drive_search_files"]("Roadmap")
    assert files["count"] == 1
    assert files["files"][0]["id"] == "f1"

    doc = tools["drive_read_file"]("f1")
    assert doc["content"] == "Q1 milestones"

    events = tools["calendar_list_events"](7, 10)
    assert events["count"] == 1
    assert events["events"][0]["summary"] == "Standup"

    created = tools["calendar_create_event"]("Demo", "2026-12-15T16:00:00Z", "2026-12-15T16:30:00Z")
    assert created["status"] == "created"
    assert created["id"] == "e2"
