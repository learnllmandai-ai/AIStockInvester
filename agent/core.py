"""Core Gemini tool-calling agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Callable, Literal

import google.genai as genai
from google.genai import types

from agent.mcp_bridge import MCPTool

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate standalone AI agent with access to custom tools. "
    "Use tools whenever factual lookup, calculations, file operations, or saved notes "
    "are needed, and explain your final answer clearly based on the observed results. "
    "Only claim that you inspected files or external accounts when successful tool results "
    "confirm it. Report tool failures narrowly: a Google Workspace authentication error "
    "does not indicate anything about Alpaca. Never ask users to paste API secrets into "
    "chat; direct them to the app's password fields. Alpaca tools in this app are paper-only."
)


@dataclass(frozen=True)
class ToolStep:
    """Record of a single tool invocation made during an agent turn."""

    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class AgentEvent:
    """Progress event emitted during an agent turn for UI streaming."""

    kind: Literal["model_step", "tool_call", "tool_result"]
    step: int
    tool_name: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Final output and metadata returned by one agent turn."""

    text: str
    steps: list[ToolStep] = field(default_factory=list)
    iterations: int = 0
    total_tokens: int | None = None
    hit_step_limit: bool = False


class GeminiAgent:
    """Stateful Gemini agent running an explicit multi-step tool-calling loop."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools: list[Callable[..., dict[str, Any]]] | None = None,
        mcp_tools: list[MCPTool] | None = None,
        temperature: float = 0.2,
        max_steps: int = 8,
        client: Any | None = None,
    ) -> None:
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if client is None and not resolved_key:
            raise ValueError("A Gemini API key is required (set GEMINI_API_KEY or pass api_key).")

        self.client = client if client is not None else genai.Client(api_key=resolved_key)
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_steps = max(1, max_steps)
        self.history: list[types.Content] = []
        self.tools: list[Callable[..., dict[str, Any]]] = []
        self._tool_map: dict[str, Callable[..., dict[str, Any]]] = {}
        self.mcp_tools: list[MCPTool] = list(mcp_tools or [])
        self.set_tools(tools or [])

    def set_tools(self, tools: list[Callable[..., dict[str, Any]]]) -> None:
        """Replace the active list of tool callables."""
        self.tools = list(tools)
        self._tool_map = {fn.__name__: fn for fn in self.tools}

    def set_mcp_tools(self, tools: list[MCPTool]) -> None:
        """Replace the active MCP-backed tools."""
        self.mcp_tools = list(tools)

    def reset(self) -> None:
        """Clear conversation history."""
        self.history.clear()

    def _build_config(self) -> types.GenerateContentConfig:
        function_declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.input_schema,
            )
            for tool in self.mcp_tools
        ]
        configured_tools: list[Any] = list(self.tools)
        if function_declarations:
            configured_tools.append(types.Tool(function_declarations=function_declarations))
        if configured_tools:
            return types.GenerateContentConfig(
                system_instruction=self.system_prompt,
                temperature=self.temperature,
                tools=configured_tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=self.temperature,
        )

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        tool_fn = self._tool_map.get(name)
        if tool_fn is None:
            mcp_tool = next((tool for tool in self.mcp_tools if tool.name == name), None)
            if mcp_tool is not None:
                return mcp_tool.call(args)
        if tool_fn is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            result = tool_fn(**args)
            return result if isinstance(result, dict) else {"result": result}
        except Exception as exc:
            return {"error": f"Tool '{name}' raised {type(exc).__name__}: {exc}"}

    def run_turn(
        self,
        user_message: str,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> AgentResult:
        """Send a user message and execute tool calls until the model finishes."""
        self.history.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_message)],
            )
        )

        collected_steps: list[ToolStep] = []
        total_tokens = 0
        has_token_usage = False

        for step_idx in range(1, self.max_steps + 1):
            if on_event:
                on_event(AgentEvent(kind="model_step", step=step_idx))

            response = self.client.models.generate_content(
                model=self.model,
                contents=self.history,
                config=self._build_config(),
            )

            usage = getattr(response, "usage_metadata", None)
            if usage and getattr(usage, "total_token_count", None) is not None:
                total_tokens += int(usage.total_token_count)
                has_token_usage = True

            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                self.history.append(candidates[0].content)

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    text = "(The model returned an empty response.)"
                return AgentResult(
                    text=text,
                    steps=collected_steps,
                    iterations=step_idx,
                    total_tokens=total_tokens if has_token_usage else None,
                )

            response_parts: list[types.Part] = []
            for call in function_calls:
                call_name = call.name
                call_args = dict(call.args or {})
                if on_event:
                    on_event(
                        AgentEvent(
                            kind="tool_call",
                            step=step_idx,
                            tool_name=call_name,
                            payload={"args": call_args},
                        )
                    )

                result = self._execute_tool(call_name, call_args)
                collected_steps.append(ToolStep(name=call_name, args=call_args, result=result))

                if on_event:
                    on_event(
                        AgentEvent(
                            kind="tool_result",
                            step=step_idx,
                            tool_name=call_name,
                            payload={"result": result},
                        )
                    )

                response_parts.append(
                    types.Part.from_function_response(name=call_name, response=result)
                )

            self.history.append(types.Content(role="user", parts=response_parts))

        return AgentResult(
            text=(
                f"Reached the maximum tool-calling limit ({self.max_steps} steps). "
                "You can increase 'Max tool steps' in the sidebar or ask a follow-up question."
            ),
            steps=collected_steps,
            iterations=self.max_steps,
            total_tokens=total_tokens if has_token_usage else None,
            hit_step_limit=True,
        )
