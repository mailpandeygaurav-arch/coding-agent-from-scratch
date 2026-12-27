"""Tools the model can call. Every path is checked to stay inside the workspace."""
from __future__ import annotations

import fnmatch
import shlex
import subprocess
import sys
from pathlib import Path

MAX_OUT = 4000


class ToolError(Exception):
    """Shown to the model as the tool result, so it can try something else."""


class Workspace:
    def __init__(self, root: str | Path, protected: list[str] | None = None) -> None:
        self.root = Path(root).resolve()
        self.protected = protected or [".git/*", ".env", ".agent/*"]

    def path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"'{rel}' is outside the workspace")
        return p

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.root))

    def is_protected(self, rel: str) -> bool:
        return any(fnmatch.fnmatch(rel, pat) for pat in self.protected)

    # ---- read-only tools -------------------------------------------------------------
    def list_files(self, path: str = ".") -> str:
        base = self.path(path)
        files = [self.rel(p) for p in sorted(base.rglob("*")) if p.is_file()
                 and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(self.root).parts)]
        return "\n".join(files[:200]) or "(no files)"

    def read_file(self, path: str, line_start: int | str | None = None, line_end: int | str | None = None) -> str:
        p = self.path(path)
        if not p.is_file():
            raise ToolError(f"no such file: {path}")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        lo, hi = int(line_start or 1), int(line_end or len(lines))
        return "\n".join(f"{i:4} {lines[i - 1]}" for i in range(max(lo, 1), min(hi, len(lines)) + 1))[:MAX_OUT * 2]

    def search(self, pattern: str, path: str = ".") -> str:
        hits = []
        for p in sorted(self.path(path or ".").rglob("*")):
            rel = p.relative_to(self.root)
            if not p.is_file() or any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pattern.lower() in line.lower():
                    hits.append(f"{rel}:{i}: {line.strip()}")
        return "\n".join(hits[:50]) or f"no matches for '{pattern}'"

    # ---- writing tools (checkpointed by the loop before they run) -----------------------
    def edit_file(self, path: str, old: str, new: str) -> str:
        p = self.path(path)
        text = p.read_text(encoding="utf-8") if p.is_file() else None
        if text is None:
            raise ToolError(f"no such file: {path}")
        count = text.count(old)
        if count != 1:
            raise ToolError(f"'old' must match exactly once in {path}, found {count}. Read the file and copy the exact text.")
        p.write_text(text.replace(old, new), encoding="utf-8")
        return f"edited {path}"

    def write_file(self, path: str, content: str) -> str:
        p = self.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {path} ({len(content)} chars)"

    def run_command(self, command: str, timeout: int = 60) -> str:
        """No shell: pipes, redirects and && are not interpreted, so one command means one command."""
        argv = shlex.split(command)
        if argv and argv[0] in ("python", "python3"):
            argv[0] = sys.executable          # same Python as the agent, so the venv's pytest is found
        try:
            r = subprocess.run(argv, cwd=self.root, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as e:
            raise ToolError(f"command not found: {e.filename}") from e
        except subprocess.TimeoutExpired as e:
            raise ToolError(f"timed out after {timeout}s") from e
        out = (r.stdout + r.stderr).strip()
        return f"exit code {r.returncode}\n{out[-MAX_OUT:]}"


SPECS = [
    ("list_files", "List files in the workspace.", {"path": "folder, default ."}, []),
    ("read_file", "Read a file, with line numbers. Optionally only some lines.",
     {"path": "file path", "line_start": ("first line (optional)", "integer"), "line_end": ("last line (optional)", "integer")},
     ["path"]),
    ("search", "Find lines containing some text.", {"pattern": "text to find", "path": "folder to search (optional)"}, ["pattern"]),
    ("edit_file", "Replace exact text in a file. 'old' must appear exactly once.",
     {"path": "file path", "old": "exact text to replace", "new": "replacement text"}, ["path", "old", "new"]),
    ("write_file", "Create or overwrite a file.", {"path": "file path", "content": "full file content"}, ["path", "content"]),
    ("run_command", "Run one command in the workspace (no shell). May need the user's permission.",
     {"command": "for example: python -m pytest -q"}, ["command"]),
    ("research", "Ask a sub-agent to look something up in the code. It reads files in its own context and returns "
     "a short summary, so your context stays small.", {"question": "what to find out"}, ["question"]),
]
READ_ONLY = {"list_files", "read_file", "search"}
WRITES = {"edit_file", "write_file"}


def _prop(v: str | tuple[str, str]) -> dict:
    """'description' means a string; ('description', 'integer') sets the type. Providers like Groq enforce it."""
    desc, typ = (v, "string") if isinstance(v, str) else v
    return {"type": typ, "description": desc}


def tool_specs(names: set[str] | None = None) -> list[dict]:
    """The tools as function definitions for models with native tool calling."""
    return [{"type": "function", "function": {
        "name": n, "description": d,
        "parameters": {"type": "object", "required": req,
                       "properties": {k: _prop(v) for k, v in props.items()}}}}
        for n, d, props, req in SPECS if names is None or n in names]
