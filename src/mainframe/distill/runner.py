"""The one process the distiller spawns: headless `claude -p`, isolated from the
user's setup.

A plain `claude -p` loads the user's CLAUDE.md, MCP servers and tools, and
follows them; the distiller needs a pure text-in, JSON-out call. So it gets
its own system prompt, no MCP servers, project settings only, every tool
disallowed, one turn and no session file. The marker in its environment makes
the capture hook skip anything it fires.
"""
import json
import os
import shutil
import subprocess

from mainframe.distill import CHILD_ENV

SYSTEM = "You are a precise information extractor. You never use tools; you answer with JSON only."
TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebFetch", "WebSearch",
         "Agent", "Skill", "ToolSearch", "TodoWrite", "NotebookEdit")


def isolated_args(model: str) -> list[str]:
    return ["-p", "--model", model, "--no-session-persistence", "--max-turns", "1",
            "--system-prompt", SYSTEM, "--strict-mcp-config", "--setting-sources", "project",
            "--disallowedTools", *TOOLS, "--output-format", "json"]


def claude_call(model: str, prompt: str, timeout: float = 900, command: list[str] | None = None) -> dict:
    """{ok, text, cost_usd, error}: a failure is never an empty success."""
    out = {"ok": False, "text": "", "cost_usd": 0.0, "error": ""}
    if command is None:
        exe = shutil.which("claude")
        if not exe:
            return dict(out, error="claude executable not found on PATH")
        command = [exe]
    try:
        proc = subprocess.run([*command, *isolated_args(model)], input=prompt, capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout, env=dict(os.environ, **{CHILD_ENV: "1"}))
    except subprocess.TimeoutExpired:
        return dict(out, error=f"timed out after {timeout:g} s")
    except OSError as e:
        return dict(out, error=f"could not start claude: {e}")
    if proc.returncode != 0:
        return dict(out, error=f"exit {proc.returncode}: {proc.stderr.strip()[-300:]}")
    try:
        res = json.loads(proc.stdout)
    except ValueError:
        return dict(out, error=f"output is not JSON: {proc.stdout.strip()[:200]}")
    cost = float(res.get("total_cost_usd") or 0) if isinstance(res, dict) else 0.0
    if not isinstance(res, dict) or res.get("is_error") or not isinstance(res.get("result"), str):
        return dict(out, cost_usd=cost, error=f"no result: {str(res)[:200]}")
    return dict(out, ok=True, text=res["result"], cost_usd=cost)
