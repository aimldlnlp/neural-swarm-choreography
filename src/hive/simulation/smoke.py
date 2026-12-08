"""Record a small scripted-velocity physics smoke run, not a controller benchmark."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import uuid

import mujoco
import numpy as np

from hive.config import WorldConfig
from hive.simulation.world import World


def record_smoke(config: WorldConfig, seed: int, seconds: float, output: Path) -> Path:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("duration must be finite and positive")
    steps = round(seconds / config.control_timestep_s)
    if steps < 1 or not math.isclose(steps * config.control_timestep_s, seconds, abs_tol=1e-9):
        raise ValueError("duration must be an integer number of control ticks")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"physics-smoke-{uuid.uuid4().hex}"
    run.mkdir()
    manifest = {"schema_version": 1, "status": "running", "kind": "scripted physics smoke; not a controller evaluation", "seed": seed,
                "created_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "python": platform.python_version(),
                "os": platform.platform(), "cpu": platform.processor(), "numpy": np.__version__, "mujoco": mujoco.__version__,
                "config": "resolved_config.json", "model": "model.xml", "rollout": "rollout.npz", "contacts": "contacts.json"}
    def save_manifest():
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save_manifest()
    try:
        (run / "resolved_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        world = World(config)
        (run / "model.xml").write_text(world.xml, encoding="utf-8")
        world.reset(seed)
        positions, velocities, qpos, qvel, timestamps = [], [], [], [], []
        commands, forces, contacts = [], [], []
        def capture():
            state = world.state()
            positions.append(state.positions)
            velocities.append(state.velocities)
            qpos.append(world.data.qpos.copy())
            qvel.append(world.data.qvel.copy())
            timestamps.append(state.time)
        capture()
        for _ in range(steps):
            command = np.tile([0.2, 0.0], (config.agent_count, 1))
            result = world.step_control(command)
            commands.append(result.clipped_commands)
            forces.append(result.forces)
            contacts.extend({"time_s": time, "pair": pair} for time, pair in result.contact_onsets)
            capture()
        np.savez_compressed(run / "rollout.npz", timestamps=np.asarray(timestamps), positions=np.asarray(positions),
                            velocities=np.asarray(velocities), qpos=np.asarray(qpos), qvel=np.asarray(qvel),
                            commands=np.asarray(commands), forces=np.asarray(forces), agent_ids=np.arange(config.agent_count, dtype=np.int32))
        (run / "contacts.json").write_text(json.dumps(contacts, indent=2), encoding="utf-8")
        manifest["warnings"] = [int(item.number) for item in world.data.warning]
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_manifest()
    return run
