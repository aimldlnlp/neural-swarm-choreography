"""Version 1 world-frame observation contract shared by controllers."""
from dataclasses import dataclass
import math

import numpy as np

from hive.simulation.world import WorldState

FEATURE_COUNT = 26
NEIGHBOR_COUNT = 4


@dataclass(frozen=True)
class ObservationBatch:
    features: np.ndarray
    neighbor_ids: np.ndarray


class ObservationBuilder:
    def __init__(self, sensing_radius_m: float, neighbor_count: int = NEIGHBOR_COUNT):
        if not math.isfinite(sensing_radius_m) or sensing_radius_m <= 0:
            raise ValueError("sensing radius must be finite and positive")
        if neighbor_count != NEIGHBOR_COUNT:
            raise ValueError("schema v1 requires exactly four neighbor slots")
        self.radius = sensing_radius_m

    def build(self, state: WorldState, target_positions, target_velocities,
              active_mask=None, physical_mask=None) -> ObservationBatch:
        p = np.asarray(state.positions, dtype=np.float64)
        v = np.asarray(state.velocities, dtype=np.float64)
        target = np.asarray(target_positions, dtype=np.float64)
        reference_velocity = np.asarray(target_velocities, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or any(x.shape != p.shape for x in (v, target, reference_velocity)):
            raise ValueError("positions, velocities and targets must have matching [N, 2] shapes")
        if not all(np.isfinite(x).all() for x in (p, v, target, reference_velocity)):
            raise ValueError("positions, velocities and targets must be finite")
        n = p.shape[0]
        ids = np.asarray(state.agent_ids)
        if ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or len(np.unique(ids)) != n:
            raise ValueError("agent IDs must be unique nonnegative integers with shape [N]")
        active = np.ones(n, dtype=bool) if active_mask is None else np.asarray(active_mask)
        physical = np.ones(n, dtype=bool) if physical_mask is None else np.asarray(physical_mask)
        if active.shape != (n,) or physical.shape != (n,) or active.dtype != bool or physical.dtype != bool:
            raise ValueError("masks must be boolean arrays with shape [N]")
        if np.any(active & ~physical):
            raise ValueError("an active agent must be physically present")
        features = np.zeros((n, FEATURE_COUNT), dtype=np.float32)
        neighbor_ids = np.full((n, NEIGHBOR_COUNT), -1, dtype=np.int64)
        for i in np.flatnonzero(active):
            relative = p - p[i]
            distances = np.linalg.norm(relative, axis=1)
            eligible = physical & (distances <= self.radius)
            eligible[i] = False
            candidates = np.flatnonzero(eligible)
            selected = candidates[np.lexsort((ids[candidates], distances[candidates]))][:NEIGHBOR_COUNT]
            k = len(selected)
            features[i, :6] = np.concatenate((v[i], target[i] - p[i], reference_velocity[i]))
            features[i, 6:6 + 2 * k] = relative[selected].reshape(-1)
            features[i, 14:14 + 2 * k] = (v[selected] - v[i]).reshape(-1)
            features[i, 22:22 + k] = 1
            neighbor_ids[i, :k] = ids[selected]
        if not np.isfinite(features).all():
            raise ValueError("features exceed float32 finite range")
        return ObservationBatch(features, neighbor_ids)
