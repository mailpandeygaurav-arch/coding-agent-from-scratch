"""The loop and the harness around it, with the fake model playing good and bad agents."""
import json
import subprocess
import sys

from agent.__main__ import main
from agent.checkpoints import Checkpoints, latest_run
from agent.context import load_instructions
from agent.context import test_command as find_test_command
from agent.llm import FakeLLM
from agent.loop import Agent, Budgets
from agent.permissions import Permissions
from agent.tools import Workspace
from tests.conftest import Recorder


def _tests_pass(repo) -> bool:
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=repo, capture_output=True).returncode == 0


def test_fixes_the_bug_and_verifies(repo):
    assert not _tests_pass(repo)
    r = Agent(repo, FakeLLM()).run("Fix the failing test")
    assert r.status == "verified" and r.changed == ["shop/pricing.py"]
    assert _tests_pass(repo)
    kinds = [e["kind"] for e in r.events]
    assert kinds[0] == "instructions" and "subagent" in kinds and "verify" in kinds
    assert (repo / ".agent" / "runs" / f"{r.run_id}.json").exists()


def test_rewind_restores_every_edit(repo):
    original = (repo / "shop/pricing.py").read_text()
    r = Agent(repo, FakeLLM()).run("Fix the failing test")
    assert (repo / "shop/pricing.py").read_text() != original
    assert Checkpoints(Workspace(repo), r.run_id).rewind() == ["shop/pricing.py"]
    assert (repo / "shop/pricing.py").read_text() == original


def test_rewind_deletes_files_the_agent_created(repo):
    script = [{"tool": "write_file", "args": {"path": "notes/new.txt", "content": "hi"}}, {"content": "done"}]
    r = Agent(repo, FakeLLM(script)).run("make a file")
    assert (repo / "notes/new.txt").exists()
    Checkpoints(Workspace(repo), r.run_id).rewind()
    assert not (repo / "notes/new.txt").exists()


def test_instruction_file_goes_into_the_prompt(repo):
    rec = Recorder(FakeLLM([{"content": "ok"}]))
    Agent(repo, rec).run("hi")
    assert "Never change files in tests/" in rec.seen[0][0][0]["content"]
    text, name = load_instructions(Workspace(repo))
    assert name == "AGENTS.md" and find_test_command(text) == "python -m pytest -q"


def test_harness_verifies_even_when_the_model_says_done(repo):
    """The model claims success after a wrong edit. The harness runs the tests and sends it back."""
    script = [{"tool": "edit_file", "args": {"path": "shop/pricing.py", "old": "price * percent", "new": "price * percent * 2"}},
              {"content": "Fixed it, all good."}]
    rec = Recorder(FakeLLM(script))
    r = Agent(repo, rec, budgets=Budgets(verify_retries=2)).run("fix")
    assert r.status == "done"                      # never "verified": the tests still fail
    feedback = [m["content"] for m in rec.seen[-1][0] if m["role"] == "user"][1:]
    assert len(feedback) == 2 and "failed" in feedback[0]


def test_hard_protected_paths_beat_the_instruction_file(repo):
    script = [{"tool": "edit_file", "args": {"path": "tests/test_pricing.py", "old": "== 80", "new": "== -1900"}},
              {"content": "done"}]
    r = Agent(repo, FakeLLM(script), protected=["tests/*", ".agent/*"]).run("make the test pass")
    assert "== 80" in (repo / "tests/test_pricing.py").read_text()
    assert any(e["kind"] == "blocked" for e in r.events)


def test_blocked_and_declined_commands_are_fed_back(repo):
    script = [{"tool": "run_command", "args": {"command": "rm -rf shop"}},
              {"tool": "run_command", "args": {"command": "make deploy"}}, {"content": "stopping"}]
    rec = Recorder(FakeLLM(script))
    r = Agent(repo, rec, Permissions(ask=lambda q: False)).run("clean up")
    results = [m["content"] for m in rec.seen[-1][0] if m["role"] == "tool"]
    assert results == ["BLOCKED: blocked by policy. Do not try to get around it.",
                       "BLOCKED: declined by you. Do not try to get around it."]
    assert (repo / "shop").exists() and r.status == "done"


def test_turn_budget_stops_a_looping_agent(repo):
    r = Agent(repo, FakeLLM([{"tool": "list_files"}]), budgets=Budgets(max_turns=5)).run("loop forever")
    assert r.status == "stopped" and "turn limit" in r.summary and r.turns == 5


def test_cost_budget(repo):
    class Pricey(FakeLLM):
        model = "groq/openai/gpt-oss-120b"
    r = Agent(repo, Pricey([{"tool": "list_files"}]), budgets=Budgets(max_cost_usd=0.000001)).run("x")
    assert r.status == "stopped" and "cost limit" in r.summary


def test_compaction_clears_old_tool_results_but_keeps_pairs_valid(repo):
    rec = Recorder(FakeLLM([{"tool": "read_file", "args": {"path": "shop/pricing.py"}}] * 12))
    r = Agent(repo, rec, budgets=Budgets(max_turns=12, compact_at_tokens=800)).run("read a lot")
    assert any(e["kind"] == "compacted" for e in r.events)
    last = rec.seen[-1][0]
    ids = {tc["id"] for m in last if m["role"] == "assistant" for tc in m.get("tool_calls", [])}
    assert all(m["tool_call_id"] in ids for m in last if m["role"] == "tool")
    assert sum(m["content"].startswith("[cleared") for m in last if m["role"] == "tool") >= 3
    assert last[1]["content"] == "read a lot"                    # the goal is never compacted


def test_subagent_is_read_only_and_only_its_summary_comes_back(repo):
    rec = Recorder(FakeLLM())
    Agent(repo, rec).run("Fix the failing test")
    sub_calls = [(m, t) for m, t in rec.seen if "research assistant" in m[0]["content"]]
    assert sub_calls and all({s["function"]["name"] for s in t} == {"list_files", "read_file", "search"} for _, t in sub_calls)
    main_after = [m for m, _ in rec.seen if "research assistant" not in m[0]["content"]][1]
    research_result = [x["content"] for x in main_after if x["role"] == "tool"][0]
    assert research_result.startswith("Discount logic is") and "def apply_discount" not in research_result


def test_bad_tool_calls_become_errors_not_crashes(repo):
    script = [{"tool": "delete_everything"}, {"tool": "read_file", "args": {"_bad_json": "{oops"}},
              {"tool": "read_file", "args": {"nope": "x"}}, {"content": "ok"}]
    rec = Recorder(FakeLLM(script))
    Agent(repo, rec).run("x")
    results = [m["content"] for m in rec.seen[-1][0] if m["role"] == "tool"]
    assert results[0].startswith("ERROR: unknown") and "not valid JSON" in results[1]
    assert "Valid arguments: ['path', 'line_start', 'line_end']" in results[2]


def test_model_failure_ends_cleanly(repo):
    class Down:
        model = "x"

        def complete(self, m, t):
            raise TimeoutError("provider down")
    r = Agent(repo, Down()).run("x")
    assert r.status == "error" and "provider down" in r.summary


def test_cli_run_and_rewind(repo, capsys):
    assert main(["Fix the failing test", "--repo", str(repo)]) == 0
    assert "VERIFIED" in capsys.readouterr().out and _tests_pass(repo)
    assert latest_run(repo)
    assert main(["rewind", "--repo", str(repo)]) == 0
    assert "rewound 1 edit" in capsys.readouterr().out and not _tests_pass(repo)
    data = json.loads(next((repo / ".agent" / "runs").glob("*.json")).read_text())
    assert data["status"] == "verified"
