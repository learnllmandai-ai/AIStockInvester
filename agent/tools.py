"""Custom tools for the standalone Gemini AI agent.

Every tool returns a JSON-serializable dictionary and uses type hints plus
Google-style docstrings so the google-genai SDK can expose it directly as a
function declaration.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
import math
import operator
from pathlib import Path
import re
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agent.google_workspace import build_google_workspace_tools

DEFAULT_WORKSPACE_DIR = Path("agent_workspace")
MEMORY_FILENAME = "memory.json"

TOOL_GROUPS: dict[str, dict[str, Any]] = {
    "utility": {
        "label": "Time & calculator",
        "description": "Get the current date/time in any timezone and evaluate math expressions safely.",
        "default": True,
    },
    "workspace": {
        "label": "Workspace files",
        "description": "List, read, and write files inside the sandboxed agent_workspace folder.",
        "default": True,
    },
    "memory": {
        "label": "Persistent notes",
        "description": "Save and recall key-value notes stored in agent_workspace/memory.json.",
        "default": True,
    },
    "web": {
        "label": "Web page reader",
        "description": "Fetch and extract readable text from public http/https URLs.",
        "default": False,
    },
    "google_workspace": {
        "label": "Google Workspace (Gmail, Drive, Calendar)",
        "description": "Search/send Gmail, search/read Google Drive files, and list/create Calendar events.",
        "default": True,
    },
    "paper_trading": {
        "label": "Paper trading MCP",
        "description": "Connect to Alpaca's simulated-money MCP account. Live trading is disabled.",
        "default": False,
    },
}

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_MATH_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
}


class _VisibleTextParser(HTMLParser):
    """Extract visible text from HTML while skipping script and style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


def _eval_math_node(node: ast.AST) -> int | float:
    """Recursively evaluate a restricted AST math expression."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("Boolean values are not allowed in math expressions.")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude is too large.")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _MATH_FUNCTIONS.get(node.func.id)
        if func is None or node.keywords:
            raise ValueError(f"Unsupported function call: {node.func.id}")
        args = [_eval_math_node(arg) for arg in node.args]
        return func(*args)
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def _resolve_workspace_path(workspace_dir: Path, relative_path: str) -> Path:
    """Resolve a path inside workspace_dir, rejecting directory traversal."""
    workspace_root = workspace_dir.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)
    candidate = (workspace_root / relative_path).resolve()
    if not candidate.is_relative_to(workspace_root):
        raise ValueError("Access denied: path must stay inside the agent workspace.")
    return candidate


def _load_memory(memory_path: Path) -> dict[str, dict[str, str]]:
    if not memory_path.exists():
        return {}
    try:
        data = json.loads(memory_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_memory(memory_path: Path, data: dict[str, dict[str, str]]) -> None:
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def build_tools(
    workspace_dir: Path | str = DEFAULT_WORKSPACE_DIR,
    enabled_groups: set[str] | None = None,
    google_token_provider: Callable[[], str | None] | None = None,
) -> list[Callable[..., dict[str, Any]]]:
    """Create the list of custom tool callables bound to a workspace directory.

    Args:
        workspace_dir: Directory used to sandbox file and memory operations.
        enabled_groups: Optional set of tool group IDs from TOOL_GROUPS to enable.
            When None, groups marked default=True are enabled.

    Returns:
        List of Python callables ready to pass to google-genai tools config.
    """
    root = Path(workspace_dir)
    root.mkdir(parents=True, exist_ok=True)
    memory_path = root / MEMORY_FILENAME

    if enabled_groups is None:
        active_groups = {gid for gid, meta in TOOL_GROUPS.items() if meta["default"]}
    else:
        active_groups = set(enabled_groups)

    def get_current_time(timezone_name: str = "UTC") -> dict[str, Any]:
        """Get the current date and time in an IANA timezone.

        Args:
            timezone_name: IANA timezone name such as "UTC", "America/New_York",
                or "Asia/Kolkata".

        Returns:
            Dictionary with formatted timestamp, ISO string, and timezone name.
        """
        try:
            tz = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return {"error": f"Unknown timezone '{timezone_name}'. Try e.g. 'UTC' or 'America/New_York'."}
        now = datetime.now(tz)
        return {
            "timezone": timezone_name,
            "iso": now.isoformat(),
            "readable": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    def calculate(expression: str) -> dict[str, Any]:
        """Safely evaluate a mathematical expression.

        Supports +, -, *, /, //, %, **, parentheses, constants (pi, e, tau),
        and functions (abs, round, sqrt, sin, cos, tan, log, log10, exp, floor,
        ceil, min, max).

        Args:
            expression: Arithmetic expression to compute, e.g. "sqrt(144) + 2**5".

        Returns:
            Dictionary containing the numeric result or an error message.
        """
        try:
            tree = ast.parse(expression.strip(), mode="eval")
            value = _eval_math_node(tree)
            if isinstance(value, float) and value.is_integer():
                formatted: int | float = int(value)
            elif isinstance(value, float):
                formatted = round(value, 12)
            else:
                formatted = value
            return {"expression": expression, "result": formatted}
        except Exception as exc:
            return {"expression": expression, "error": str(exc)}

    def list_workspace_files(relative_path: str = ".") -> dict[str, Any]:
        """List files and folders inside the sandboxed agent workspace.

        Args:
            relative_path: Subdirectory relative to the workspace root. Defaults to ".".

        Returns:
            Dictionary with lists of files and directories inside the target path.
        """
        try:
            target = _resolve_workspace_path(root, relative_path)
            if not target.exists():
                return {"error": f"Path does not exist: {relative_path}"}
            if not target.is_dir():
                return {"error": f"Path is not a directory: {relative_path}"}
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            return {
                "path": relative_path,
                "directories": [p.name for p in entries if p.is_dir()],
                "files": [
                    {"name": p.name, "size_bytes": p.stat().st_size}
                    for p in entries
                    if p.is_file()
                ],
            }
        except Exception as exc:
            return {"error": str(exc)}

    def read_workspace_file(relative_path: str) -> dict[str, Any]:
        """Read a UTF-8 text file from the sandboxed agent workspace.

        Args:
            relative_path: File path relative to the agent workspace root.

        Returns:
            Dictionary with file contents or an error message.
        """
        try:
            target = _resolve_workspace_path(root, relative_path)
            if not target.is_file():
                return {"error": f"File not found: {relative_path}"}
            content = target.read_text(encoding="utf-8")
            if len(content) > 30_000:
                return {
                    "path": relative_path,
                    "truncated": True,
                    "content": content[:30_000],
                }
            return {"path": relative_path, "truncated": False, "content": content}
        except Exception as exc:
            return {"error": str(exc)}

    def write_workspace_file(relative_path: str, content: str) -> dict[str, Any]:
        """Create or overwrite a UTF-8 text file in the sandboxed agent workspace.

        Args:
            relative_path: Destination file path relative to the workspace root.
            content: Text content to write into the file.

        Returns:
            Dictionary confirming the file path and bytes written.
        """
        try:
            target = _resolve_workspace_path(root, relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return {
                "status": "written",
                "path": relative_path,
                "bytes_written": len(content.encode("utf-8")),
            }
        except Exception as exc:
            return {"error": str(exc)}

    def save_note(key: str, value: str) -> dict[str, Any]:
        """Save or update a persistent note in the agent's memory store.

        Args:
            key: Short identifier for the note (e.g., "user_name" or "project_goal").
            value: Content to remember under that key.

        Returns:
            Confirmation dictionary with the stored key and timestamp.
        """
        clean_key = key.strip()
        if not clean_key:
            return {"error": "Note key must not be empty."}
        memory = _load_memory(memory_path)
        updated_at = datetime.now(timezone.utc).isoformat()
        memory[clean_key] = {"value": value, "updated_at": updated_at}
        _save_memory(memory_path, memory)
        return {"status": "saved", "key": clean_key, "updated_at": updated_at}

    def recall_notes(query: str = "") -> dict[str, Any]:
        """Search or list persistent notes saved in the agent's memory store.

        Args:
            query: Optional case-insensitive search substring. Leave empty to list all notes.

        Returns:
            Dictionary of matching notes.
        """
        memory = _load_memory(memory_path)
        q = query.strip().lower()
        if not q:
            return {"count": len(memory), "notes": memory}
        matches = {
            k: v
            for k, v in memory.items()
            if q in k.lower() or q in str(v.get("value", "")).lower()
        }
        return {"count": len(matches), "query": query, "notes": matches}

    def fetch_webpage(url: str) -> dict[str, Any]:
        """Fetch a public HTTP or HTTPS webpage and extract readable text.

        Args:
            url: Full URL starting with http:// or https://.

        Returns:
            Dictionary containing status, URL, and extracted text (truncated to 12000 chars).
        """
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return {"error": "URL must start with http:// or https:// and include a host."}
        req = Request(
            url.strip(),
            headers={"User-Agent": "GeminiStandaloneAgent/0.1"},
        )
        try:
            with urlopen(req, timeout=10) as resp:
                raw = resp.read(250_000)
                content_type = resp.headers.get("Content-Type", "")
                charset = resp.headers.get_content_charset() or "utf-8"
                decoded = raw.decode(charset, errors="replace")
                if "html" in content_type.lower() or "<html" in decoded[:500].lower():
                    parser = _VisibleTextParser()
                    parser.feed(decoded)
                    text = parser.get_text()
                else:
                    text = decoded.strip()
                return {
                    "url": resp.geturl(),
                    "status_code": getattr(resp, "status", 200),
                    "truncated": len(text) > 12_000,
                    "content": text[:12_000],
                }
        except Exception as exc:
            return {"url": url, "error": str(exc)}

    tools: list[Callable[..., dict[str, Any]]] = []
    if "utility" in active_groups:
        tools.extend([get_current_time, calculate])
    if "workspace" in active_groups:
        tools.extend([list_workspace_files, read_workspace_file, write_workspace_file])
    if "memory" in active_groups:
        tools.extend([save_note, recall_notes])
    if "web" in active_groups:
        tools.append(fetch_webpage)
    if "google_workspace" in active_groups:
        provider = google_token_provider or (lambda: None)
        tools.extend(build_google_workspace_tools(provider))
    return tools
