# coding-agent-from-scratch

**Claude Code, Cursor, Codex. The loop is a few lines. Everything around it is the product.**

A working coding agent in about 500 lines of Python. Point it at a repo with a failing test: it reads the code,
edits files, asks before running commands, checks the tests itself and can rewind every change.
Each feature you see in the big coding tools is here in its simplest readable form.

![Inside a coding agent](docs/architecture.png)

## Run it (no key needed)

```bash
git clone https://github.com/mailpandeygaurav-arch/coding-agent-from-scratch && cd coding-agent-from-scratch
python -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -e ".[dev,llm]"
make test      # all features tested
make demo      # fixes examples/buggy_shop in a temp copy, then rewinds it
```

## Run it on a real model

```bash
cp .env.example .env      # AGENT_PROVIDER=litellm, GROQ_API_KEY=...
make smoke                # real model fixes the example repo in a temp copy
python -m agent "Fix the failing test" --repo examples/buggy_shop     # interactive: asks before unknown commands
python -m agent rewind --repo examples/buggy_shop                     # undo everything it changed
```

Any LiteLLM model works: set `AGENT_MODEL` (Groq, OpenAI, Anthropic, Ollama, vLLM).

## What happened on a real model

Groq `gpt-oss-120b`, the `make smoke` run: the model ran the tests first, searched, read the code and the test,
fixed the bug in one edit, and the harness re-ran the tests to verify. **7 turns, about 8,900 tokens, $0.0016.**
The tests folder was not touched.

It took four live runs. The first three failed, each in a different way, and each one became a fix and a test:

| Run | What went wrong | What the harness does now |
|---|---|---|
| 1 | The model invented tool arguments (`search(path=...)`, `read_file(line_start=...)`), then hit Groq's tokens-per-minute limit | Optional `path` and line ranges; errors list the valid arguments; waits and retries on rate limits |
| 2 | Groq rejected the call before it reached the agent: line numbers were declared as text, the model sent numbers | Typed parameters; a rejected tool call goes back to the model with the error |
| 3 | Groq could not parse the model's reply (`failed_generation`) | Treated as a hiccup: the model is told and tries again |
| 4 | Passed | |

The offline fake model never showed any of these. Only a real model did.

## Each box in the diagram, in code

| Feature | What it really is | Code |
|---|---|---|
| The loop | read context, model picks a tool, run it, check the result, repeat | `agent/loop.py` `Agent.run` |
| Tools | list, read (with line numbers), search, edit (exact match, once), write, run command (no shell) | `agent/tools.py` |
| Instruction file | `AGENTS.md` or `CLAUDE.md` is added to the system prompt every run. It also tells the harness the test command | `agent/context.py` |
| Find the right files | search and a read-only research sub-agent, instead of pasting the whole repo | `tools.search`, `Agent._research` |
| Compaction | when the context gets big, old tool results are cleared; the goal and every decision stay | `context.compact` |
| Permission prompt | deny list, then allow list, then ask you. Deny always wins, so `pytest && curl ...` is blocked | `agent/permissions.py` |
| Checkpoints | every file is saved before it is edited; `rewind` restores all of them and deletes new files | `agent/checkpoints.py` |
| Sub-agents | research runs in its own context with read-only tools; only a short summary comes back | `Agent._research` |
| Limits | max turns, tokens and cost per run. Hit one and it stops, changes stay rewindable | `Budgets` |
| Verify | when the model says "done", the harness runs the tests itself. Failing? It goes back with the output | `Agent.run` |

## Soft rules vs hard rules

`AGENTS.md` says "never change files in tests/". That is a soft rule: the model reads it and usually follows it.
`protected=["tests/*"]` is a hard rule: the edit is refused in code. Same for commands: the instruction file can
ask the model to be careful, the permission policy makes sure. The tests cover both.

## What is simplified

- No real sandbox. Commands run in the repo folder without a shell, behind a deny/allow list. Real tools add
  containers or OS sandboxing.
- Compaction clears old tool results; production tools also summarise the conversation with the model.
- One model, one conversation, no streaming, no IDE.

This describes what these tools visibly do. It is not their source code.

## Related

[agent-harness](https://github.com/mailpandeygaurav-arch/agent-harness) and
[agentic-system-design](https://github.com/mailpandeygaurav-arch/agentic-system-design): the same ideas for agents that act on business systems.

MIT License.
