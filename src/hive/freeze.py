"""Verify that a recorded teacher/simulator snapshot still matches its sources."""
import hashlib
import json
from pathlib import Path


def verify_teacher_snapshot(snapshot_path: str | Path, project_root: str | Path) -> None:
    root = Path(project_root).resolve()
    snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    sources = snapshot.get("source_sha256")
    if snapshot.get("schema_version") != 1 or not isinstance(sources, dict) or not sources:
        raise ValueError("invalid teacher snapshot")
    for name, expected in sources.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"missing or invalid snapshot source: {name}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"teacher snapshot source changed: {name}")
