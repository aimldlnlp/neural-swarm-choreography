"""Development-only expert checks; not a final evaluation or training dataset."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import tomllib
import uuid

import mujoco
import numpy as np

from hive.config import WorldConfig
from hive.controllers import ControllerConfig, local_expert
from hive.formations import formation, assign_targets, validate_targets, make_transition
from hive.observations import ObservationBuilder
from hive.simulation.world import World


@dataclass(frozen=True)
class DynamicCriteria:
    tracking_start_s: float = 10.0
    tracking_end_s: float = 60.0
    tracking_rmse_limit_m: float = .25
    target_distance_m: float = .20
    required_agent_fraction: float = .95
    required_time_fraction: float = .95

    def __post_init__(self):
        vals = asdict(self)
        if any(type(v) not in (int, float) or not np.isfinite(v) for v in vals.values()):
            raise ValueError("dynamic criteria must be finite numbers")
        if not (0 <= self.tracking_start_s < self.tracking_end_s <= 60):
            raise ValueError("invalid tracking window")
        if self.target_distance_m <= 0 or self.tracking_rmse_limit_m <= 0:
            raise ValueError("distance and RMSE limits must be positive")
        if not (0 < self.required_agent_fraction <= 1 and 0 < self.required_time_fraction <= 1):
            raise ValueError("achievement fractions must be in (0, 1]")


def load_validation_config(path: str | Path) -> tuple[DynamicCriteria, list[int]]:
    with Path(path).open("rb") as file:
        raw = tomllib.load(file)
    if raw.pop("schema_version", None) != 1:
        raise ValueError("unsupported validation schema version")
    seeds = raw.pop("seeds", None)
    if not isinstance(seeds, list) or not seeds or any(type(x) is not int or x < 0 for x in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique nonnegative integers")
    try:
        return DynamicCriteria(**raw), seeds
    except TypeError as exc:
        raise ValueError(f"invalid validation configuration: {exc}") from exc


def tracking_metrics(times, errors, achievement, dt: float, criteria: DynamicCriteria) -> tuple[float, float, bool]:
    times, errors, achievement = (np.asarray(x, dtype=float) for x in (times, errors, achievement))
    if times.ndim != 1 or len(times) < 2 or errors.shape != times.shape or achievement.shape != times.shape:
        raise ValueError("tracking arrays must have matching one-dimensional shapes")
    if not all(np.isfinite(x).all() for x in (times, errors, achievement)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("tracking samples and timestep must be finite")
    if np.any(errors < 0) or np.any((achievement < 0) | (achievement > 1)) or not np.allclose(np.diff(times), dt, rtol=1e-7, atol=1e-9):
        raise ValueError("tracking samples must be nonnegative, bounded and uniformly timed")
    start, end = criteria.tracking_start_s, criteria.tracking_end_s
    count = (end - start) / dt
    if not np.isclose(count, round(count)) or times[0] > start + 1e-9 or times[-1] < end - 1e-9:
        raise ValueError("tracking window must be fully observed and aligned to ticks")
    mask = (times >= start - 1e-9) & (times < end - 1e-9)
    if mask.sum() != round(count):
        raise ValueError("tracking window has an unexpected number of samples")
    rmse = float(np.sqrt(np.mean(errors[mask] ** 2)))
    fraction = float(np.mean(achievement[mask] >= criteria.required_agent_fraction))
    return rmse, fraction, rmse <= criteria.tracking_rmse_limit_m and fraction >= criteria.required_time_fraction


def run_episode(config: WorldConfig, controller: ControllerConfig, family: str, seed: int, next_family: str | None = None):
    world = World(config)
    start_slots = formation(family, config.agent_count)
    validate_targets(start_slots, config)
    initial = world.reset(seed)
    assignment = assign_targets(initial.positions, start_slots)
    start = start_slots[assignment]
    transition = None
    transition_assignment = None
    if next_family is not None:
        end_slots = formation(next_family, config.agent_count)
        validate_targets(end_slots, config)
        transition_assignment = assign_targets(start_slots, end_slots)
        end_slots = end_slots[transition_assignment]
        transition = make_transition(start, end_slots[assignment], 10., config)
    builder = ObservationBuilder(config.sensing_radius_m, config.neighbor_count)
    dt = config.control_timestep_s
    if not np.isclose(round(30 / dt) * dt, 30) or not np.isclose(round(2 / dt) * dt, 2):
        raise ValueError("development duration and hold window must align to control ticks")
    errors, achievements, contacts, times = [], [], [], []
    hold_start, completion = None, None
    zero_velocity = np.zeros_like(start)
    for tick in range(round(30 / dt) + 1):
        state = world.state()
        if transition is None or state.time < 10:
            target, velocity = start, zero_velocity
        else:
            target, velocity = transition.reference(state.time - 10)
        distances = np.linalg.norm(state.positions - target, axis=1)
        error = float(np.sqrt(np.mean(distances**2)))
        achievement = float(np.mean(distances <= .20))
        times.append(state.time)
        errors.append(error)
        achievements.append(achievement)
        if error <= .15 and achievement >= .95:
            if hold_start is None:
                hold_start = state.time
            if completion is None and state.time - hold_start >= 2 - 1e-9:
                completion = hold_start
        else:
            hold_start = None
        if tick == round(30 / dt):
            break
        features = builder.build(state, target, velocity).features
        result = world.step_control(local_expert(features, controller))
        contacts.extend({"time_s": t, "pair": pair} for t, pair in result.contact_onsets)
        if not np.isfinite(result.state.positions).all() or not np.isfinite(result.state.velocities).all():
            raise RuntimeError("non-finite simulation state")
    errors = np.asarray(errors)
    achievements = np.asarray(achievements)
    times = np.asarray(times)
    tail = times >= times[-1] - 5 - 1e-9
    episode_rmse = float(np.sqrt(np.mean(errors[:-1]**2)))
    final_window = times >= times[-1] - 2 - 1e-9
    success = completion is not None if transition is None else episode_rmse <= .25 and bool(np.all(achievements[final_window] >= .95))
    return {"family": family, "next_family": next_family, "seed": seed, "status": "completed", "duration_s": float(times[-1]),
            "assignment": assignment.tolist(), "transition_slot_assignment": transition_assignment.tolist() if transition_assignment is not None else None,
            "completion_time_s": completion if transition is None else None, "success": success,
            "final_achievement": float(achievements[-1]), "steady_rmse_m": float(np.sqrt(np.mean(errors[tail]**2))),
            "episode_rmse_m": episode_rmse, "transition_rmse_m": float(np.sqrt(np.mean(errors[(times >= 10) & (times < 20)]**2))) if transition else None,
            "contact_count": len(contacts), "contacts": contacts, "warnings": [int(w.number) for w in world.data.warning],
            "times_s": times.tolist(), "rmse_m": errors.tolist(), "achievement": achievements.tolist()}


def validate_expert(config: WorldConfig, controller: ControllerConfig, output: Path, seeds=None) -> Path:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"expert-development-{uuid.uuid4().hex}"
    run.mkdir()
    manifest = {"status": "running", "kind": "development expert checks; not final evaluation", "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "os": platform.platform(), "numpy": np.__version__, "mujoco": mujoco.__version__,
                "command": sys.argv, "world_config": asdict(config), "controller_config": asdict(controller), "seeds": list(seeds) if seeds is not None else [1, 2, 3, 4, 5],
                "families": ["ring", "spiral", "ellipse", "grid"], "transitions": [["ring", "spiral"], ["spiral", "ellipse"], ["ellipse", "grid"], ["grid", "ring"]],
                "duration_s": 30, "transition_window_s": [10, 20], "episodes": "episodes.jsonl"}
    def write_manifest():
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_manifest()
    try:
        with (run / "episodes.jsonl").open("w", encoding="utf-8") as file:
            for family in manifest["families"]:
                for next_family in (None, dict(manifest["transitions"])[family]):
                    for seed in manifest["seeds"]:
                        try:
                            result = run_episode(config, controller, family, seed, next_family)
                        except Exception as exc:
                            result = {"family": family, "next_family": next_family, "seed": seed, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                        file.write(json.dumps(result, allow_nan=False) + "\n")
                        file.flush()
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_manifest()
    return run


def run_choreography(config: WorldConfig, controller: ControllerConfig, seed: int,
                     initial_distance_power: int = 1, instrument_acquisition: bool = False,
                     criteria: DynamicCriteria | None = None, predict=local_expert):
    """Development version of the full 60 s nominal schedule with eased rotation."""
    criteria = criteria or DynamicCriteria()
    families = ("ring", "spiral", "ellipse", "grid", "ring")
    slots = formation(families[0], config.agent_count)
    validate_targets(slots, config)
    world = World(config)
    initial = world.reset(seed)
    assignment = assign_targets(initial.positions, slots, distance_power=initial_distance_power)
    start = slots[assignment]
    transitions, mappings = [], []
    for family in families[1:]:
        end = formation(family, config.agent_count)
        validate_targets(end, config)
        mapping = assign_targets(start, end)
        end = end[mapping]
        transitions.append(make_transition(start, end, 10., config))
        mappings.append(mapping.tolist())
        start = end
    if np.max(np.linalg.norm(start, axis=1)) + config.agent_radius_m + config.target_clearance_m > config.arena_size_m / 2:
        raise ValueError("rotating targets cannot maintain wall clearance")
    omega = .1
    if np.max(np.linalg.norm(start, axis=1)) * omega > 1.0:
        raise ValueError("rotating reference speed limit violated")
    dt = config.control_timestep_s
    if not np.isclose(round(60 / dt) * dt, 60) or not np.isclose(round(2 / dt) * dt, 2):
        raise ValueError("schedule and success window must align with control ticks")
    builder = ObservationBuilder(config.sensing_radius_m, config.neighbor_count)
    times, errors, achievements, contacts = [], [], [], []
    diagnostic = {"positions": [], "velocities": [], "targets": [], "commands": [], "forces": []}
    for tick in range(round(60 / dt) + 1):
        state = world.state()
        t = tick * dt
        if t < 10:
            target, velocity = transitions[0].start, np.zeros_like(start)
        elif t < 50:
            segment = min(int((t - 10) // 10), 3)
            target, velocity = transitions[segment].reference(t - (10 + segment * 10))
        else:
            elapsed = t - 50
            a = min(elapsed / 2, 1)
            if elapsed <= 2:
                angle = omega * 2 * (2.5 * a**4 - 3 * a**5 + a**6)
                angular_velocity = omega * (10 * a**3 - 15 * a**4 + 6 * a**5)
            else:
                angle = omega * (elapsed - 1)
                angular_velocity = omega
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            target = start @ rotation.T
            velocity = angular_velocity * np.column_stack((-target[:, 1], target[:, 0]))
        distances = np.linalg.norm(state.positions - target, axis=1)
        times.append(state.time)
        errors.append(float(np.sqrt(np.mean(distances**2))))
        achievements.append(float(np.mean(distances <= criteria.target_distance_m)))
        if instrument_acquisition and tick <= round(10 / dt):
            diagnostic["positions"].append(state.positions.copy())
            diagnostic["velocities"].append(state.velocities.copy())
            diagnostic["targets"].append(target.copy())
        if tick == round(60 / dt):
            break
        features = builder.build(state, target, velocity).features
        command = predict(features, controller)
        step = world.step_control(command)
        if instrument_acquisition and tick < round(10 / dt):
            diagnostic["commands"].append(command.copy())
            diagnostic["forces"].append(step.forces.copy())
        contacts.extend({"time_s": t, "pair": pair} for t, pair in step.contact_onsets)
        if not np.isfinite(step.state.positions).all() or not np.isfinite(step.state.velocities).all():
            raise RuntimeError("non-finite simulation state")
    times, errors, achievements = map(np.asarray, (times, errors, achievements))
    rmse = float(np.sqrt(np.mean(errors[:-1]**2)))
    tracking_rmse, time_fraction, success = tracking_metrics(times, errors, achievements, dt, criteria)
    result = {"seed": seed, "status": "completed", "episode_rmse_m": rmse, "full_episode_rmse_target_met": rmse <= criteria.tracking_rmse_limit_m,
            "tracking_rmse_m": tracking_rmse, "tracking_achievement_time_fraction": time_fraction, "tracking_success": success,
            "segment_rmse_m": [float(np.sqrt(np.mean(errors[(times >= t - 1e-9) & (times < t + 10 - 1e-9)]**2))) for t in range(0, 60, 10)],
            "final_achievement": float(achievements[-1]), "initial_assignment": assignment.tolist(), "transition_assignments": mappings,
            "contact_count": len(contacts), "contacts": contacts, "warnings": [int(w.number) for w in world.data.warning],
            "times_s": times.tolist(), "rmse_m": errors.tolist(), "achievement": achievements.tolist(),
            "initial_distance_power": initial_distance_power}
    if instrument_acquisition:
        result["acquisition_trace"] = {key: np.asarray(value) for key, value in diagnostic.items()}
    return result


def validate_choreography(config: WorldConfig, controller: ControllerConfig, output: Path,
                          criteria: DynamicCriteria | None = None, seeds=None) -> Path:
    criteria = criteria or DynamicCriteria()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"choreography-development-{uuid.uuid4().hex}"
    run.mkdir()
    manifest = {"status": "running", "kind": "60 s nominal development choreography; not final evaluation",
                "created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "os": platform.platform(),
                "numpy": np.__version__, "mujoco": mujoco.__version__, "command": sys.argv, "world_config": asdict(config),
                "controller_config": asdict(controller), "dynamic_criteria": asdict(criteria),
                "seeds": list(seeds) if seeds is not None else [1, 2, 3, 4, 5], "angular_speed_rad_per_s": .1,
                "rotation_ramp_s": 2, "episodes": "episodes.jsonl"}
    def save():
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    try:
        with (run / "episodes.jsonl").open("w", encoding="utf-8") as file:
            for seed in manifest["seeds"]:
                try:
                    result = run_choreography(config, controller, seed, criteria=criteria)
                except Exception as exc:
                    result = {"seed": seed, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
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
