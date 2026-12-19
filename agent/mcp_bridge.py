"""MCP client bridge for paper-only external tools."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
import sysconfig
import threading
from typing import Any


@dataclass(frozen=True)
class MCPTool:
    """A discovered MCP tool adapted for Gemini function calling."""

    name: str
    description: str
    input_schema: dict[str, Any]
    bridge: "MCPBridge"

    def call(self, args: dict[str, Any]) -> dict[str, Any]:
        """Call this tool through its MCP server."""
        return self.bridge.call(self.name, args)


class MCPBridge:
    """Discover and invoke tools from one stdio MCP server.

    A fresh short-lived MCP session is used for each operation. This keeps the
    Streamlit rerun model simple and guarantees subprocess cleanup after every
    paper-trading request.
    """

    def __init__(self, command: str, args: list[str], env: dict[str, str]) -> None:
        self.command = command
        self.args = args
        self.env = env

    def _parameters(self) -> Any:
        from mcp import StdioServerParameters

        return StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env,
        )

    async def _discover_async(self) -> list[MCPTool]:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        async with stdio_client(self._parameters()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return [
                    MCPTool(
                        name=tool.name,
                        description=tool.description or f"MCP tool: {tool.name}",
                        input_schema=dict(tool.input_schema or {"type": "object"}),
                        bridge=self,
                    )
                    for tool in result.tools
                ]

    async def _call_async(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        async with stdio_client(self._parameters()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, args)
                if result.structured_content is not None:
                    payload: Any = result.structured_content
                else:
                    payload = [
                        getattr(item, "text", str(item))
                        for item in (result.content or [])
                    ]
                if isinstance(payload, dict):
                    response = dict(payload)
                else:
                    response = {"content": payload}
                if result.is_error:
                    response.setdefault("error", f"MCP tool '{name}' returned an error.")
                return response

    @staticmethod
    def _run(coro: Any) -> Any:
        """Run async MCP code from Streamlit/Gemini's synchronous tool loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        result: list[Any] = []
        error: list[BaseException] = []

        def runner() -> None:
            try:
                result.append(asyncio.run(coro))
            except BaseException as exc:
                error.append(exc)

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()
        thread.join()
        if error:
            raise error[0]
        return result[0]

    def discover(self) -> list[MCPTool]:
        return self._run(self._discover_async())

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._run(self._call_async(name, args))
        except Exception as exc:
            return {"error": f"MCP tool '{name}' failed: {type(exc).__name__}: {exc}"}


def build_paper_trading_mcp_tools(
    api_key: str | None = None,
    secret_key: str | None = None,
) -> tuple[list[MCPTool], str | None]:
    """Connect to the official Alpaca MCP server in paper-only mode."""
    resolved_api_key = (api_key or os.getenv("ALPACA_API_KEY", "")).strip()
    resolved_secret_key = (secret_key or os.getenv("ALPACA_SECRET_KEY", "")).strip()
    if not resolved_api_key or not resolved_secret_key:
        return [], "Add Alpaca paper-account keys in Settings or set ALPACA_API_KEY and ALPACA_SECRET_KEY."

    command = os.getenv("ALPACA_MCP_COMMAND", "uvx").strip()
    args = os.getenv("ALPACA_MCP_ARGS", "alpaca-mcp-server").split()
    python_scripts = sysconfig.get_path("scripts")
    env = {
        "PATH": os.pathsep.join(
            path for path in (python_scripts, os.environ.get("PATH", "")) if path
        ),
        "ALPACA_API_KEY": resolved_api_key,
        "ALPACA_SECRET_KEY": resolved_secret_key,
        "ALPACA_PAPER_TRADE": "true",
    }
    toolsets = os.getenv("ALPACA_TOOLSETS", "account,trading,assets,stock-data,news").strip()
    if toolsets:
        env["ALPACA_TOOLSETS"] = toolsets

    try:
        tools = MCPBridge(command, args, env).discover()
    except Exception as exc:
        return [], f"Could not connect to the Alpaca paper MCP server: {type(exc).__name__}: {exc}"
    if not tools:
        return [], (
            "The Alpaca MCP server started but exposed no tools. Check the server's "
            "toolset configuration and installation."
        )
    return tools, None
