"""Persistent, conservative mission resource limits."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import uuid


def init_mission(output: Path) -> Path:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mission = output / ("mission-" + uuid.uuid4().hex)
    mission.mkdir()
    state = {"started_utc": datetime.now(timezone.utc).isoformat(), "initial_free_bytes": shutil.disk_usage(mission).free,
             "max_elapsed_seconds": 12 * 3600, "min_free_bytes": 15 * 1024**3, "max_additional_bytes": 20 * 1024**3,
             "max_cpu_threads": 8, "max_download_bytes": 200 * 1024**2}
    (mission / "mission.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return mission


def check_limits(mission: Path) -> None:
    mission = Path(mission)
    state = json.loads((mission / "mission.json").read_text(encoding="utf-8"))
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(state["started_utc"])).total_seconds()
    free = shutil.disk_usage(mission).free
    if elapsed >= state["max_elapsed_seconds"]:
        raise RuntimeError("mission 12-hour limit reached")
    if free < state["min_free_bytes"] or state["initial_free_bytes"] - free >= state["max_additional_bytes"]:
        raise RuntimeError("mission disk limit or free-space reserve reached")
    if "flagship_initial_free_bytes" in state and state["flagship_initial_free_bytes"] - free >= state["flagship_max_additional_bytes"]:
        raise RuntimeError("flagship working-storage limit reached")
