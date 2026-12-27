"""The loop: read context -> model picks a tool -> run it -> check the result -> repeat.

Everything else in this file is the harness around that loop: permissions, checkpoints,
budgets, compaction, a sub-agent, and verifying before "done".
"""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from agent.checkpoints import Checkpoints
from agent.context import SYSTEM, compact, estimate_tokens, load_instructions, test_command
from agent.llm import cost
from agent.permissions import Permissions
from agent.tools import READ_ONLY, WRITES, ToolError, Workspace, tool_specs

SUB_SYSTEM = """You are a research assistant inside a code repository. You can only read: list_files, read_file,
search. Answer the question in at most 5 short lines, naming files and functions. No tool call in your final reply."""


@dataclass
class Budgets:
    max_turns: int = 20
    max_tokens: int = 120_000
    max_cost_usd: float = 0.10
    compact_at_tokens: int = 6_000
    verify_retries: int = 2


@dataclass
class Result:
    status: str                    # done | verified | stopped | error
    summary: str
    run_id: str
    turns: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    changed: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, root, client, permissions: Permissions | None = None, budgets: Budgets | None = None,
                 on_event: Callable[[dict], None] | None = None, sub: bool = False, protected: list[str] | None = None) -> None:
        self.ws = Workspace(root, protected)
        self.client, self.perms = client, permissions or Permissions()
        self.b, self.sub, self.on_event = budgets or Budgets(), sub, on_event
        self.run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.checkpoints = None if sub else Checkpoints(self.ws, self.run_id)
        self.turns = self.tokens = 0
        self.cost = 0.0
        self.changed: list[str] = []
        self.events: list[dict] = []

    def emit(self, kind: str, **data) -> None:
        e = {"kind": kind, **data}
        self.events.append(e)
        if self.on_event:
            self.on_event(e)

    # ---- the loop ------------------------------------------------------------------------
    def run(self, task: str) -> Result:
        instructions, source = load_instructions(self.ws)
        system = SUB_SYSTEM if self.sub else SYSTEM
        if instructions and not self.sub:
            system += f"\n\nProject instructions from {source} (follow them):\n{instructions}"
            self.emit("instructions", file=source)
        verify_cmd = test_command(instructions)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
        tools = tool_specs(READ_ONLY if self.sub else None)
        retries = self.b.verify_retries
        while True:
            stop = self._over_budget()
            if stop:
                return self._result("stopped", f"Stopped: {stop}. Changes are checkpointed; run `rewind` to undo.")
            if estimate_tokens(messages) > self.b.compact_at_tokens:
                n = compact(messages)
                if n:
                    self.emit("compacted", cleared_tool_results=n, tokens_now=estimate_tokens(messages))
            try:
                resp = self.client.complete(messages, tools)
            except Exception as e:  # noqa: BLE001 - provider errors end the run cleanly
                return self._result("error", f"Model call failed: {type(e).__name__}: {str(e)[:300]}")
            self.turns += 1
            self.tokens += sum(resp["usage"])
            self.cost += cost(getattr(self.client, "model", ""), resp["usage"])
            calls = resp["tool_calls"]
            msg = {"role": "assistant", "content": resp["content"] or ""}
            if calls:
                msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in calls]
            messages.append(msg)
            if not calls:                                           # the model says it is done
                if verify_cmd and self.changed and not self.sub:
                    out = self.ws.run_command(verify_cmd)
                    passed = out.startswith("exit code 0")
                    self.emit("verify", command=verify_cmd, passed=passed)
                    if not passed and retries > 0:
                        retries -= 1
                        messages.append({"role": "user", "content": f"The harness ran `{verify_cmd}` and it failed:\n"
                                         f"{out[-1500:]}\nFix it, or explain why you can't."})
                        continue
                    return self._result("verified" if passed else "done", resp["content"])
                return self._result("done", resp["content"])
            for c in calls:
                out = self._execute(c["name"], c["args"])
                self.emit("tool", name=c["name"], args=c["args"], result=out[:200])
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": out})

    # ---- one tool call ---------------------------------------------------------------------
    def _execute(self, name: str, args: dict) -> str:
        allowed = READ_ONLY if self.sub else READ_ONLY | WRITES | {"run_command", "research"}
        if name not in allowed:
            return f"ERROR: unknown or not allowed tool '{name}'"
        if "_bad_json" in args:
            return "ERROR: tool arguments were not valid JSON"
        try:
            if name in READ_ONLY:
                return getattr(self.ws, name)(**args)
            if name in WRITES:
                rel = args.get("path", "")
                ok, why = self.perms.check_write(rel, self.ws.is_protected(rel))
                if not ok:
                    self.emit("blocked", tool=name, why=why)
                    return f"BLOCKED: {why}. Do not try to get around it."
                self.checkpoints.save(rel)                          # before the edit, always
                out = getattr(self.ws, name)(**args)
                if rel not in self.changed:
                    self.changed.append(rel)
                return out
            if name == "run_command":
                ok, why = self.perms.check_command(args.get("command", ""))
                self.emit("permission", command=args.get("command"), allowed=ok, why=why)
                return self.ws.run_command(args["command"]) if ok else f"BLOCKED: {why}. Do not try to get around it."
            return self._research(args.get("question", ""))
        except ToolError as e:
            return f"ERROR: {e}"
        except TypeError:
            spec = next(t["function"]["parameters"] for t in tool_specs({name}))
            return (f"ERROR: bad arguments for {name}: {sorted(args)}. "
                    f"Valid arguments: {list(spec['properties'])}, required: {spec['required']}")

    def _research(self, question: str) -> str:
        """A sub-agent with its own context and read-only tools. Only its summary comes back."""
        left = Budgets(max_turns=min(8, self.b.max_turns - self.turns), max_tokens=self.b.max_tokens - self.tokens,
                       max_cost_usd=self.b.max_cost_usd - self.cost)
        sub = Agent(self.ws.root, self.client, Permissions(), left, sub=True)
        res = sub.run(question)
        self.turns += sub.turns
        self.tokens += sub.tokens
        self.cost += sub.cost
        self.emit("subagent", question=question, turns=sub.turns, tokens=sub.tokens)
        return res.summary or "(sub-agent found nothing)"

    def _over_budget(self) -> str | None:
        if self.turns >= self.b.max_turns:
            return f"turn limit ({self.b.max_turns})"
        if self.tokens >= self.b.max_tokens:
            return f"token limit ({self.b.max_tokens})"
        if self.cost >= self.b.max_cost_usd:
            return f"cost limit (${self.b.max_cost_usd})"
        return None

    def _result(self, status: str, summary: str) -> Result:
        self.emit("end", status=status)
        r = Result(status, summary, self.run_id, self.turns, self.tokens, round(self.cost, 6), list(self.changed), self.events)
        if not self.sub:
            log = self.ws.root / ".agent" / "runs"
            log.mkdir(parents=True, exist_ok=True)
            (log / f"{self.run_id}.json").write_text(json.dumps(r.__dict__, indent=2, default=str))
        return r
