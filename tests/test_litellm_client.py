"""Real-model client with litellm mocked. Skipped if litellm isn't installed."""
from types import SimpleNamespace

import pytest

litellm = pytest.importorskip("litellm")
from agent.llm import LiteLLMClient, cost  # noqa: E402


def resp(content=None, calls=()):
    tcs = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tcs or None))],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def test_tool_calls_normalised(monkeypatch):
    seen = []
    calls = [("read_file", '{"path": "a.py"}'), ("x", "{bad")]
    monkeypatch.setattr(litellm, "completion", lambda **kw: seen.append(kw) or resp(calls=calls))
    out = LiteLLMClient("groq/openai/gpt-oss-120b").complete([{"role": "user", "content": "hi"}], [{"type": "function"}])
    assert out["tool_calls"][0] == {"id": "c0", "name": "read_file", "args": {"path": "a.py"}}
    assert out["tool_calls"][1]["args"] == {"_bad_json": "{bad"} and out["usage"] == (100, 10)
    assert seen[0]["tool_choice"] == "auto" and seen[0]["temperature"] == 0


def test_plain_answer(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: resp(content="all done"))
    out = LiteLLMClient("m").complete([], [])
    assert out == {"content": "all done", "tool_calls": [], "usage": (100, 10)}


def test_cost():
    assert cost("groq/openai/gpt-oss-120b", (1_000_000, 1_000_000)) == pytest.approx(0.75)
    assert cost("unknown", (10, 10)) == 0


def test_rate_limit_waits_then_retries(monkeypatch):
    calls, slept = [], []

    def flaky(**kw):
        calls.append(1)
        if len(calls) < 3:
            raise litellm.RateLimitError("Rate limit reached. Please try again in 5.055s.", "groq", "m")
        return resp(content="ok")
    monkeypatch.setattr(litellm, "completion", flaky)
    out = LiteLLMClient("m", sleep=slept.append).complete([], [])
    assert out["content"] == "ok" and len(calls) == 3 and slept == [pytest.approx(6.055), pytest.approx(6.055)]


def test_rate_limit_gives_up_after_retries(monkeypatch):
    def always(**kw):
        raise litellm.RateLimitError("Rate limit reached", "groq", "m")
    monkeypatch.setattr(litellm, "completion", always)
    with pytest.raises(litellm.RateLimitError):
        LiteLLMClient("m", retries=2, sleep=lambda s: None).complete([], [])
