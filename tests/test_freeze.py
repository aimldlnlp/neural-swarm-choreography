import hashlib
import json
from pathlib import Path

import pytest

from hive.freeze import verify_teacher_snapshot


def test_current_teacher_snapshot_matches_project():
    root = Path(__file__).resolve().parents[1]
    verify_teacher_snapshot(root / "configs/teacher_freeze.json", root)


def test_snapshot_detects_changed_and_missing_sources(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("validated", encoding="utf-8")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"schema_version": 1, "source_sha256": {"source.txt": hashlib.sha256(source.read_bytes()).hexdigest()}}), encoding="utf-8")
    verify_teacher_snapshot(snapshot, tmp_path)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        verify_teacher_snapshot(snapshot, tmp_path)
    source.unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_teacher_snapshot(snapshot, tmp_path)


def test_snapshot_rejects_path_outside_project(tmp_path):
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"schema_version": 1, "source_sha256": {"../outside": "hash"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid"):
        verify_teacher_snapshot(snapshot, tmp_path)
