"""CLI.   python -m agent "fix the failing test" --repo examples/buggy_shop
          python -m agent rewind --repo examples/buggy_shop"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from agent.checkpoints import Checkpoints, latest_run
from agent.llm import make_client
from agent.loop import Agent, Budgets
from agent.permissions import Permissions
from agent.tools import Workspace

ICONS = {"tool": "->", "permission": "??", "blocked": "XX", "verify": "OK", "subagent": "=>", "compacted": "<>",
         "instructions": "md", "end": "--"}


def ask(question: str) -> bool:
    return input(f"\n  {question}  [y/N] ").strip().lower() in ("y", "yes")


def show(e: dict) -> None:
    k = e["kind"]
    if k == "tool":
        print(f"  {ICONS[k]} {e['name']}({', '.join(f'{a}={str(v)[:40]!r}' for a, v in e['args'].items())})")
        print(f"     {e['result'].splitlines()[0][:100] if e['result'] else ''}")
    elif k != "end":
        print(f"  {ICONS.get(k, '..')} {k}: {', '.join(f'{a}={v}' for a, v in e.items() if a != 'kind')}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="agent")
    p.add_argument("task", help='what to do, or "rewind" to undo the last run')
    p.add_argument("--repo", default=".")
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--yes", action="store_true", help="allow every command that isn't blocked (careful)")
    a = p.parse_args(argv)
    if a.task == "rewind":
        run = latest_run(Workspace(a.repo).root)
        files = Checkpoints(Workspace(a.repo), run).rewind() if run else []
        print(f"rewound {len(files)} edit(s): {files}" if files else "nothing to rewind")
        return 0
    client = make_client()
    print(f"model: {getattr(client, 'model', '?')}   repo: {a.repo}\n")
    agent = Agent(a.repo, client, Permissions(ask=(lambda q: True) if a.yes else ask), Budgets(max_turns=a.max_turns), on_event=show)
    r = agent.run(a.task)
    print(f"\n{r.status.upper()}: {r.summary}")
    print(f"turns={r.turns} tokens={r.tokens} cost=${r.cost_usd:.5f} changed={r.changed}")
    if r.changed:
        print(f'undo with: python -m agent rewind --repo {a.repo}')
    return 0 if r.status in ("done", "verified") else 1


if __name__ == "__main__":
    sys.exit(main())
