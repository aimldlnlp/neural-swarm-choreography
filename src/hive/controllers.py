"""Classical target seeking and local heuristic expert; no learned controller."""
from dataclasses import dataclass, fields
import math
from pathlib import Path
import tomllib

import numpy as np

from hive.observations import FEATURE_COUNT
from hive.simulation.world import clip_norm


@dataclass(frozen=True)
class ControllerConfig:
    target_gain_per_s: float = 1.0
    separation_gain_m_per_s: float = 1.0
    safe_distance_m: float = 0.45
    alignment_gain: float = 0.10
    cohesion_gain_per_s: float = 0.0
    epsilon_m: float = 1e-6
    max_speed_m_per_s: float = 1.5

    def __post_init__(self):
        positive = {"safe_distance_m", "epsilon_m", "max_speed_m_per_s"}
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (field.name in positive and value == 0):
                raise ValueError(f"invalid controller setting: {field.name}")


def load_controller_config(path: str | Path, max_speed_m_per_s: float) -> ControllerConfig:
    with Path(path).open("rb") as file:
        settings = tomllib.load(file)
    try:
        return ControllerConfig(**settings, max_speed_m_per_s=max_speed_m_per_s)
    except TypeError as exc:
        raise ValueError(f"invalid controller configuration: {exc}") from exc


def _validate(features) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT or not np.isfinite(x).all():
        raise ValueError("observations must be finite with shape [N, 26]")
    masks = x[:, 22:26]
    if not np.isin(masks, (0, 1)).all():
        raise ValueError("neighbor masks must be binary")
    valid = masks.astype(bool)
    if np.any(x[:, 6:14].reshape(-1, 4, 2)[~valid]) or np.any(x[:, 14:22].reshape(-1, 4, 2)[~valid]):
        raise ValueError("missing neighbor slots must be zero padded")
    return x


def target_seeking(features, config: ControllerConfig) -> np.ndarray:
    x = _validate(features)
    output = x[:, 4:6] + config.target_gain_per_s * x[:, 2:4]
    return clip_norm(output, config.max_speed_m_per_s).astype(np.float32)


def local_expert(features, config: ControllerConfig) -> np.ndarray:
    x = _validate(features)
    positions = x[:, 6:14].reshape(-1, 4, 2)
    velocities = x[:, 14:22].reshape(-1, 4, 2)
    valid = x[:, 22:26].astype(bool)
    distances = np.linalg.norm(positions, axis=2)
    if np.any(valid & (distances < config.epsilon_m)):
        index = np.argwhere(valid & (distances < config.epsilon_m))[0]
        raise ValueError(f"degenerate coincident neighbor at row {index[0]}, slot {index[1]}")
    separation_weight = np.maximum(0, 1 - distances / config.safe_distance_m) * valid
    separation = (-positions / np.maximum(distances[..., None], config.epsilon_m) * separation_weight[..., None]).sum(axis=1)
    count = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    alignment = (velocities * valid[..., None]).sum(axis=1) / count
    cohesion = (positions * valid[..., None]).sum(axis=1) / count
    output = (x[:, 4:6] + config.target_gain_per_s * x[:, 2:4]
              + config.separation_gain_m_per_s * separation
              + config.alignment_gain * alignment + config.cohesion_gain_per_s * cohesion)
    return clip_norm(output, config.max_speed_m_per_s).astype(np.float32)
