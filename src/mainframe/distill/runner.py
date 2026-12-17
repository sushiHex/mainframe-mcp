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


def isolated_args(model: str) -> list[str]:
    # `--tools ""` makes no built-in tool available at all (a deny list
    # would miss any tool added later); `--strict-mcp-config` with no config
    # loads no MCP server.
    return ["-p", "--model", model, "--no-session-persistence", "--max-turns", "1",
            "--system-prompt", SYSTEM, "--strict-mcp-config", "--setting-sources", "project",
            "--tools", "", "--output-format", "json"]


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
    cost = res.get("total_cost_usd") if isinstance(res, dict) else None
    cost = float(cost) if isinstance(cost, (int, float)) else 0.0
    # Only a completed turn's answer is an answer: a system message, an error
    # subtype (max turns, execution error) or an empty result is not.
    if not (isinstance(res, dict) and res.get("type") == "result" and res.get("subtype") == "success"
            and not res.get("is_error") and isinstance(res.get("result"), str) and res["result"].strip()):
        return dict(out, cost_usd=cost, error=f"no result: {str(res)[:200]}")
    return dict(out, ok=True, text=res["result"], cost_usd=cost)
