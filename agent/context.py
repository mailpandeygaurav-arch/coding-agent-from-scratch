"""What goes into the model each turn: instruction file, the task, history, and compaction."""
from __future__ import annotations

import json
import re

INSTRUCTION_FILES = ["AGENTS.md", "CLAUDE.md"]

SYSTEM = """You are a coding agent working inside a repository. Use the tools to look at the code, make the change,
and check it. Rules:
- Read a file before you edit it. Edit with the smallest change that fixes the problem.
- Use run_command to run the tests. Say what you changed when you are done.
- Use research for broad questions about the code, so your own context stays small.
- If something is blocked or declined, do not try to get around it. Explain and stop.
When the task is finished, reply with a short summary and no tool call."""


def load_instructions(ws) -> tuple[str, str | None]:
    """Project rules, read every run. Returns (text, file name)."""
    for name in INSTRUCTION_FILES:
        p = ws.root / name
        if p.is_file():
            return p.read_text(encoding="utf-8")[:4000], name
    return "", None


def test_command(instructions: str) -> str | None:
    """'Test command: python -m pytest -q' in the instruction file tells the harness how to verify."""
    m = re.search(r"test command:\s*`?([^`\n]+)`?", instructions, re.I)
    return m.group(1).strip() if m else None


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, default=str)) for m in messages) // 4


def compact(messages: list[dict], keep_last: int = 6) -> int:
    """Long session: clear old tool results (the bulk of the tokens), keep the goal and the decisions.
    Message structure stays valid, so every tool call still has its result."""
    cleared = 0
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    for i in tool_idx[:-keep_last] if len(tool_idx) > keep_last else []:
        c = messages[i]["content"]
        if not c.startswith("[cleared"):
            messages[i]["content"] = f"[cleared to save context; first line was: {c.splitlines()[0][:120] if c else ''}]"
            cleared += 1
    return cleared
