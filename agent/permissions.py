"""The permission prompt. Hard rules in code, not in the prompt: the model can ignore a prompt, not this."""
from __future__ import annotations

import re
from collections.abc import Callable

ALLOW = [r"^python3? -m pytest\b", r"^pytest\b", r"^python3? -m (ruff|mypy|unittest)\b", r"^(ls|pwd|git (status|diff|log))\b"]
DENY = [r"\brm\b", r"\bsudo\b", r"\bcurl\b", r"\bwget\b", r"\bgit (push|reset|clean|checkout)\b", r"\bchmod\b",
        r"\bpip install\b", r"\bssh\b", r"[;&|><`$]"]

Ask = Callable[[str], bool]   # shows the request to a person, returns True if they allow it


def always_no(_: str) -> bool:
    return False


class Permissions:
    def __init__(self, ask: Ask = always_no, allow: list[str] | None = None, deny: list[str] | None = None) -> None:
        self.ask = ask
        self.allow = [re.compile(p) for p in (allow or ALLOW)]
        self.deny = [re.compile(p) for p in (deny or DENY)]
        self.log: list[dict] = []

    def check_command(self, command: str) -> tuple[bool, str]:
        """deny list -> no. allow list -> yes. anything else -> ask a person."""
        cmd = command.strip()
        if any(p.search(cmd) for p in self.deny):
            decision, why = False, "blocked by policy"
        elif any(p.search(cmd) for p in self.allow):
            decision, why = True, "on the allow list"
        else:
            decision = self.ask(f"Allow this command?  {cmd}")
            why = "approved by you" if decision else "declined by you"
        self.log.append({"command": cmd, "allowed": decision, "why": why})
        return decision, why

    def check_write(self, rel: str, protected: bool) -> tuple[bool, str]:
        if protected:
            return False, f"'{rel}' is protected"
        return True, "workspace file (checkpointed)"
