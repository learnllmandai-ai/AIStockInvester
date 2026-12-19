"""Standalone Gemini AI agent package."""

from agent.core import AgentEvent, AgentResult, GeminiAgent, ToolStep
from agent.mcp_bridge import MCPTool
from agent.google_workspace import build_google_workspace_tools
from agent.tools import TOOL_GROUPS, build_tools

__all__ = [
    "AgentEvent",
    "AgentResult",
    "GeminiAgent",
    "MCPTool",
    "TOOL_GROUPS",
    "ToolStep",
    "build_google_workspace_tools",
    "build_tools",
]
