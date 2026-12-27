"""Checkpoints: save a file before every edit, so any change can be rewound."""
from __future__ import annotations

import json
import time
from pathlib import Path


class Checkpoints:
    def __init__(self, workspace, run_id: str) -> None:
        self.ws = workspace
        self.dir = workspace.root / ".agent" / "checkpoints" / run_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, rel: str) -> None:
        p = self.ws.path(rel)
        before = p.read_text(encoding="utf-8") if p.is_file() else None     # None = file did not exist
        n = len(list(self.dir.glob("*.json")))
        (self.dir / f"{n:04}.json").write_text(json.dumps({"path": rel, "before": before, "at": time.time()}))

    def entries(self) -> list[dict]:
        return [json.loads(f.read_text()) for f in sorted(self.dir.glob("*.json"))]

    def rewind(self) -> list[str]:
        """Undo every edit of this run, newest first."""
        restored = []
        for f in sorted(self.dir.glob("*.json"), reverse=True):
            e = json.loads(f.read_text())
            p = self.ws.path(e["path"])
            if e["before"] is None:
                p.unlink(missing_ok=True)
            else:
                p.write_text(e["before"], encoding="utf-8")
            restored.append(e["path"])
            f.unlink()
        return restored


def latest_run(root: Path) -> str | None:
    runs = sorted((root / ".agent" / "checkpoints").glob("*"), key=lambda p: p.stat().st_mtime)
    return runs[-1].name if runs else None
