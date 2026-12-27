"""Model clients. Both return the same shape: {"content", "tool_calls": [{id, name, args}], "usage": (in, out)}.

FakeLLM  - deterministic, offline, scripted for examples/buggy_shop. Tests and the demo use it.
LiteLLM  - real models with native tool calling (Groq, OpenAI, Anthropic, Ollama, vLLM...).
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid

PRICES = {  # USD per 1M tokens (input, output). Unknown models count as 0.
    "groq/openai/gpt-oss-120b": (0.15, 0.60),
    "groq/openai/gpt-oss-20b": (0.075, 0.30),
}


RETRYABLE = ("tool call validation failed", "failed_generation", "parsing failed")


def cost(model: str, usage: tuple[int, int]) -> float:
    pin, pout = PRICES.get(model, (0, 0))
    return (usage[0] * pin + usage[1] * pout) / 1_000_000


def _call(name: str, **args) -> dict:
    return {"content": "", "tool_calls": [{"id": "call_" + uuid.uuid4().hex[:8], "name": name, "args": args}]}


class FakeLLM:
    """Plays a sensible model for the example repo, so everything runs with no key."""

    model = "fake"

    def __init__(self, script: list[dict] | None = None) -> None:
        self.script, self.calls = script, 0

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        self.calls += 1
        done = [tc["function"]["name"] for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
        results = [m["content"] for m in messages if m["role"] == "tool"]
        if self.script is not None:                          # tests can script any behaviour
            step = self.script[min(len(done), len(self.script) - 1)] if self.script else {"content": "done"}
            out = _call(step["tool"], **step.get("args", {})) if "tool" in step else {"content": step["content"], "tool_calls": []}
        elif "research assistant" in messages[0]["content"]:
            out = self._research(done)
        else:
            out = self._main(done, results)
        size = sum(len(str(m.get("content") or "")) for m in messages) // 4
        return {**out, "usage": (size, 40)}

    @staticmethod
    def _research(done: list[str]) -> dict:
        if "search" not in done:
            return _call("search", pattern="discount")
        return {"content": "Discount logic is apply_discount() in shop/pricing.py. "
                           "tests/test_pricing.py expects percent as a whole number (20 means 20%).", "tool_calls": []}

    @staticmethod
    def _main(done: list[str], results: list[str]) -> dict:
        steps = ["research", "read_file", "edit_file", "run_command"]
        for name in steps:
            if name not in done:
                if name == "research":
                    return _call("research", question="Where is the discount calculated and what do the tests expect?")
                if name == "read_file":
                    return _call("read_file", path="shop/pricing.py")
                if name == "edit_file":
                    return _call("edit_file", path="shop/pricing.py",
                                 old="return price - price * percent", new="return price - price * percent / 100")
                return _call("run_command", command="python -m pytest -q")
        last = results[-1] if results else ""
        if "exit code 0" in last:
            return {"content": "Fixed apply_discount in shop/pricing.py: percent is a whole number, so divide by 100. "
                               "All tests pass.", "tool_calls": []}
        return {"content": "I could not get the tests to pass. Last result:\n" + last[:300], "tool_calls": []}


class LiteLLMClient:
    """Real model via LiteLLM. The key comes from .env (GROQ_API_KEY, OPENAI_API_KEY, ...)."""

    def __init__(self, model: str | None = None, timeout: float = 60, retries: int = 4, sleep=time.sleep) -> None:
        self.model = model or os.getenv("AGENT_MODEL", "groq/openai/gpt-oss-120b")
        self.timeout, self.retries, self.sleep = timeout, retries, sleep
        self.waited = 0.0

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        import litellm

        litellm.suppress_debug_info = True
        msgs = messages
        for attempt in range(self.retries + 1):
            try:
                r = litellm.completion(model=self.model, messages=msgs, tools=tools or None, temperature=0,
                                       timeout=self.timeout, **({"tool_choice": "auto"} if tools else {}))
                break
            except litellm.BadRequestError as e:          # provider could not use the reply: tell the model, try again
                err = str(e).lower()
                if not any(k in err for k in RETRYABLE) or attempt == self.retries:
                    raise
                print(f"  .. provider rejected the model's reply ({'parse error' if 'pars' in err else 'bad tool arguments'}), retrying")
                msgs = messages + [{"role": "user", "content": "Your last reply was rejected by the API: "
                                    f"{str(e)[-300:]}\nReply again: one valid tool call that matches its schema, or a plain answer."}]
            except litellm.RateLimitError as e:          # free tiers cap tokens per minute: wait, then retry
                if attempt == self.retries:
                    raise
                m = re.search(r"try again in ([\d.]+)s", str(e))
                wait = min(float(m.group(1)) + 1 if m else 2 ** (attempt + 1), 30)
                print(f"  .. rate limited, waiting {wait:.0f}s")
                self.waited += wait
                self.sleep(wait)
        msg = r.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except json.JSONDecodeError:
                args = {"_bad_json": raw}
            calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        return {"content": msg.content or "", "tool_calls": calls,
                "usage": (r.usage.prompt_tokens, r.usage.completion_tokens)}


def make_client():
    """AGENT_PROVIDER=fake (default) or litellm."""
    return LiteLLMClient() if os.getenv("AGENT_PROVIDER", "fake") != "fake" else FakeLLM()
