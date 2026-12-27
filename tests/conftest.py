import os
import shutil
from pathlib import Path

import pytest

os.environ["AGENT_PROVIDER"] = "fake"
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_shop"


@pytest.fixture
def repo(tmp_path):
    """A fresh copy of the buggy example repo for every test."""
    dst = tmp_path / "shop"
    shutil.copytree(EXAMPLE, dst, ignore=shutil.ignore_patterns(".agent", "__pycache__", ".pytest_cache"))
    return dst


class Recorder:
    """Wraps a client and keeps a copy of every message list it was sent."""

    def __init__(self, inner):
        self.inner, self.seen, self.model = inner, [], getattr(inner, "model", "fake")

    def complete(self, messages, tools):
        self.seen.append(([dict(m) for m in messages], tools))
        return self.inner.complete(messages, tools)
