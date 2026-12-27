"""Live run on a real model. Put AGENT_PROVIDER=litellm and GROQ_API_KEY in .env, then:  make smoke

Copies examples/buggy_shop to a temp folder, lets the real model fix it, and prints what happened.
Commands on the allow list run; anything else is declined automatically (no prompt during the smoke test).
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
from agent.__main__ import show  # noqa: E402
from agent.llm import LiteLLMClient  # noqa: E402
from agent.loop import Agent  # noqa: E402
from agent.permissions import Permissions  # noqa: E402

if os.getenv("AGENT_PROVIDER", "fake") == "fake" or not (os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")):
    sys.exit("Set AGENT_PROVIDER=litellm and GROQ_API_KEY in .env first.")

repo = Path(tempfile.mkdtemp()) / "shop"
shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "buggy_shop", repo)
ok = lambda: subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=repo, capture_output=True).returncode == 0  # noqa: E731
client = LiteLLMClient()
print(f"model: {client.model}\ntests pass before: {ok()}\n")
agent = Agent(repo, client, Permissions(ask=lambda q: print(f"  (declined automatically: {q})") or False), on_event=show)
r = agent.run("The tests are failing. Find the bug and fix it.")
print(f"\n{r.status.upper()}: {r.summary}")
tests_ok = ok()
print(f"\nturns={r.turns} tokens={r.tokens} cost=${r.cost_usd:.5f} changed={r.changed}")
print(f"tests pass after: {tests_ok}   tests folder untouched: {'tests/test_pricing.py' not in r.changed}")
print("\nRESULT:", "PASS" if tests_ok and r.status == "verified" else "CHECK THE OUTPUT ABOVE")
sys.exit(0 if tests_ok else 1)
