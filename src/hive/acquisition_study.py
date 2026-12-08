"""Paired development-only acquisition diagnostics, no held-out evaluation."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import uuid

import mujoco
import numpy as np

from hive.config import WorldConfig
from hive.controllers import ControllerConfig
from hive.development import run_choreography
from hive.formations import assign_targets


def ideal_acquisition_bound(positions, targets, speed_cap: float, acquisition_s: float, episode_s: float) -> tuple[float, np.ndarray]:
    """Optimistic continuous-time RMSE bound, conditional on no actual overspeed.

    Assumes instantaneous maximum speed, straight paths and zero subsequent error.
    Cubic assignment is optimal here only when all candidate trips fit in the acquisition window.
    """
    p, q = np.asarray(positions, dtype=float), np.asarray(targets, dtype=float)
    if not all(np.isfinite(v) and v > 0 for v in (speed_cap, acquisition_s, episode_s)) or acquisition_s > episode_s:
        raise ValueError("durations and speed cap must be finite and positive")
    assignment = assign_targets(p, q, distance_power=3)
    all_distances = np.linalg.norm(p[:, None] - q[None, :], axis=-1)
    if np.any(all_distances > speed_cap * acquisition_s):
        raise ValueError("bound requires all possible trips to fit in acquisition window")
    distances = np.linalg.norm(p - q[assignment], axis=1)
    return float(np.sqrt(np.mean(distances**3) / (3 * speed_cap * episode_s))), assignment


def run_study(config: WorldConfig, controller: ControllerConfig, output: Path, seeds: list[int]) -> Path:
    if not seeds or len(seeds) != len(set(seeds)) or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError("development seeds must be unique nonnegative integers")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"acquisition-study-{uuid.uuid4().hex}"
    run.mkdir()
    variants = (("baseline", 1, controller.target_gain_per_s), ("gain_2", 1, 2.0),
                ("cubic_assignment", 3, controller.target_gain_per_s), ("cubic_gain_2", 3, 2.0))
    manifest = {"status": "running", "kind": "paired development-only acquisition study", "created_utc": datetime.now(timezone.utc).isoformat(),
                "command": sys.argv, "world_config": asdict(config), "base_controller_config": asdict(controller), "seeds": seeds,
                "variants": [{"name": name, "initial_distance_power": power, "target_gain_per_s": gain} for name, power, gain in variants],
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "mujoco": mujoco.__version__},
                "scope": "60 s; traces cover initial 10 s; experimental assignment only for initial reference; not final evaluation"}
    def save():
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    try:
        with (run / "episodes.jsonl").open("w", encoding="utf-8") as file:
            for seed in seeds:
                for name, power, gain in variants:
                    try:
                        result = run_choreography(config, replace(controller, target_gain_per_s=gain), seed, power, True)
                        trace = result.pop("acquisition_trace")
                        trace_path = f"{name}-seed-{seed}.npz"
                        np.savez_compressed(run / trace_path, **trace)
                        result["trace"] = trace_path
                    except Exception as exc:
                        result = {"seed": seed, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    result["variant"] = name
                    file.write(json.dumps(result, allow_nan=False) + "\n")
                    file.flush()
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save()
    return run
