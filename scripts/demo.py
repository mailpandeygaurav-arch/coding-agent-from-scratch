"""Offline demo, no key: the agent fixes examples/buggy_shop in a temp copy, then rewinds it.

    python scripts/demo.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from agent.__main__ import show
from agent.checkpoints import Checkpoints
from agent.llm import FakeLLM
from agent.loop import Agent
from agent.tools import Workspace

repo = Path(tempfile.mkdtemp()) / "shop"
shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "buggy_shop", repo)


def tests() -> str:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip().splitlines()[-1]


print(f"before: {tests()}\n")
r = Agent(repo, FakeLLM(), on_event=show).run("Fix the failing test")
print(f"\n{r.status.upper()}: {r.summary}\nturns={r.turns} tokens={r.tokens} changed={r.changed}")
print(f"after:  {tests()}")
print(f"rewind: {Checkpoints(Workspace(repo), r.run_id).rewind()}  ->  {tests()}")
