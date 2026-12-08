"""Validation for the initial, proposed simulation settings."""

from dataclasses import dataclass, fields
import math
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class WorldConfig:
    schema_version: int
    agent_count: int
    arena_size_m: float
    agent_radius_m: float
    agent_mass_kg: float
    joint_damping_ns_per_m: float
    max_speed_m_per_s: float
    max_force_n: float
    servo_gain_ns_per_m: float
    physics_timestep_s: float
    control_timestep_s: float
    sensing_radius_m: float
    neighbor_count: int
    agent_height_m: float = 0.08
    spawn_clearance_m: float = 0.05
    target_clearance_m: float = 0.05
    spawn_attempts_per_agent: int = 5000

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in {"schema_version", "agent_count", "neighbor_count", "spawn_attempts_per_agent"}:
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{field.name} must be a positive integer")
            elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be finite and positive")
        if self.schema_version != 1:
            raise ValueError("unsupported schema_version")
        ratio = self.control_timestep_s / self.physics_timestep_s
        if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("control timestep must be an integer multiple of physics timestep")
        if 2 * self.agent_radius_m >= self.arena_size_m:
            raise ValueError("agent diameter must be smaller than arena size")


def load_world_config(path: str | Path) -> WorldConfig:
    with Path(path).open("rb") as file:
        data = tomllib.load(file)
    try:
        return WorldConfig(**data)
    except TypeError as exc:
        raise ValueError(f"invalid configuration fields: {exc}") from exc
