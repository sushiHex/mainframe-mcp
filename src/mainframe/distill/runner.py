"""The one process the distiller spawns: headless `claude -p`, isolated from the
user's setup.

A plain `claude -p` loads the user's CLAUDE.md, MCP servers and tools, and
follows them; the distiller needs a pure text-in, JSON-out call that behaves
the same on every machine. So it runs in safe mode, which loads no CLAUDE.md
(the user's own included: an empty directory and project-only settings keep
out only the project's), skills, MCP servers or user hooks, with its own
system prompt, no tools, one turn and no session file, from an empty
directory of its own. Safe mode still applies admin-managed policy settings
and the hooks of managed plugins; the marker in the child's environment makes
the capture hook skip anything it fires.
"""
import json
import math
import os
import shutil
import subprocess
import tempfile

from mainframe.distill import CHILD_ENV

SYSTEM = "You are a precise information extractor. You never use tools; you answer with JSON only."


def isolated_args(model: str) -> list[str]:
    # `--safe-mode` keeps the user's customizations out (managed policy and
    # managed-plugin hooks still apply); it keeps the built-in tools, so
    # `--tools ""` removes them all (a deny list would miss any tool added
    # later). `--strict-mcp-config` with no config, and project-only settings,
    # keep the same out should safe mode ever narrow.
    return ["-p", "--model", model, "--safe-mode", "--no-session-persistence", "--max-turns", "1",
            "--system-prompt", SYSTEM, "--strict-mcp-config", "--setting-sources", "project",
            "--tools", "", "--output-format", "json"]


def _cost(res) -> float:
    """The reported cost, when it is a finite, non-negative number; else 0."""
    c = res.get("total_cost_usd") if isinstance(res, dict) else None
    if isinstance(c, bool) or not isinstance(c, (int, float)):
        return 0.0
    try:
        c = float(c)
    except OverflowError:
        return 0.0
    return c if math.isfinite(c) and c >= 0 else 0.0


def claude_call(model: str, prompt: str, timeout: float = 900, command: list[str] | None = None) -> dict:
    """{ok, text, cost_usd, error}: a failure is never an empty success."""
    out = {"ok": False, "text": "", "cost_usd": 0.0, "error": ""}
    if command is None:
        exe = shutil.which("claude")
        if not exe:
            return dict(out, error="claude executable not found on PATH")
        command = [exe]
    try:
        # An empty directory of its own: no project CLAUDE.md or settings is
        # beside the child, whatever directory the caller was started from.
        with tempfile.TemporaryDirectory(prefix="mainframe-distiller-", ignore_cleanup_errors=True) as cwd:
            proc = subprocess.run([*command, *isolated_args(model)], input=prompt.encode("utf-8"),
                                  capture_output=True, timeout=timeout, cwd=cwd,
                                  env=dict(os.environ, **{CHILD_ENV: "1"}))
    except subprocess.TimeoutExpired:
        return dict(out, error=f"timed out after {timeout:g} s")
    except OSError as e:
        return dict(out, error=f"could not start claude: {e}")
    if proc.returncode != 0:
        return dict(out, error=f"exit {proc.returncode}: {proc.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    try:
        stdout = proc.stdout.decode("utf-8")
    except UnicodeDecodeError as e:
        return dict(out, error=f"output is not UTF-8: {e}")
    try:
        res = json.loads(stdout)
    except ValueError:
        return dict(out, error=f"output is not JSON: {stdout.strip()[:200]}")
    cost = _cost(res)
    # Only a completed turn's answer is an answer: a system message, an error
    # subtype (max turns, execution error) or an empty result is not.
    if not (isinstance(res, dict) and res.get("type") == "result" and res.get("subtype") == "success"
            and not res.get("is_error") and isinstance(res.get("result"), str) and res["result"].strip()):
        return dict(out, cost_usd=cost, error=f"no result: {str(res)[:200]}")
    return dict(out, ok=True, text=res["result"], cost_usd=cost)
