"""Classical geometry, minimum-distance allocation and feasible smooth references."""
from dataclasses import dataclass
import math

import numpy as np

from hive.config import WorldConfig


def _sample_curve(xy: np.ndarray, count: int, closed: bool, phase: float = 0.) -> np.ndarray:
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    total = lengths[-1]
    fractions = (np.arange(count) + phase) / count if closed else np.linspace(0, 1, count)
    distances = fractions * total
    return np.column_stack([np.interp(distances, lengths, xy[:, dim]) for dim in (0, 1)])


def formation(family: str, count: int) -> np.ndarray:
    if type(count) is not int or count < 2:
        raise ValueError("formation requires at least two agents")
    t = np.linspace(0, 2 * np.pi, 8193)
    if family == "ring":
        return 2.3 * np.column_stack((np.cos(2 * np.pi * np.arange(count) / count), np.sin(2 * np.pi * np.arange(count) / count)))
    if family == "grid":
        columns = math.ceil(math.sqrt(count))
        rows = math.ceil(count / columns)
        points = np.array([[(i % columns) * .85, (i // columns) * .85] for i in range(count)], dtype=np.float64)
        return points - np.array([(columns - 1) * .85 / 2, (rows - 1) * .85 / 2])
    if family == "ellipse":
        return _sample_curve(np.column_stack((2.8 * np.cos(t), 1.65 * np.sin(t))), count, True)
    if family == "flower":
        radius = 2.2 * (1 + .25 * np.cos(5 * t))
        return _sample_curve(np.column_stack((radius * np.cos(t), radius * np.sin(t))), count, True, .37)
    if family == "infinity":
        return _sample_curve(np.column_stack((2.5 * np.sin(t), 1.2 * np.sin(2 * t))), count, True, .23)
    if family == "spiral":
        t = np.linspace(0, 3 * np.pi, 8193)
        r = .45 + 2.2 * t / (3 * np.pi)
        return _sample_curve(np.column_stack((r * np.cos(t), r * np.sin(t))), count, False)
    if family == "double_spiral":
        first = (count + 1) // 2
        t = np.linspace(0, 2 * np.pi, 8193)
        r = .45 + 2.2 * t / (2 * np.pi)
        curve = np.column_stack((r * np.cos(t), r * np.sin(t)))
        return np.concatenate((_sample_curve(curve, first, False), -_sample_curve(curve, count - first, False)))
    raise ValueError(f"unknown formation family: {family}")


def validate_targets(points, config: WorldConfig) -> None:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("target points must be finite with shape [N, 2], N >= 2")
    if np.any(np.abs(points) > config.arena_size_m / 2 - config.agent_radius_m - config.target_clearance_m):
        raise ValueError("target wall clearance violated")
    d = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    if np.any(d[np.triu_indices(len(points), 1)] < 2 * config.agent_radius_m + config.target_clearance_m - 1e-12):
        raise ValueError("target spacing violated")


def assign_targets(positions, targets, distance_power: int = 1) -> np.ndarray:
    """Return indices minimizing summed distance**power; power 1 is the core contract."""
    p = np.asarray(positions, dtype=np.float64)
    q = np.asarray(targets, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape != q.shape or not len(p) or not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("positions and targets must be nonempty matching finite [N, 2] arrays")
    if distance_power not in (1, 3) or type(distance_power) is not int:
        raise ValueError("distance power must be 1 or the experimental value 3")
    cost = np.linalg.norm(p[:, None] - q[None, :], axis=2) ** distance_power
    n = len(p)
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    matching, way = np.zeros(n + 1, dtype=int), np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        matching[0] = i
        j = 0
        minimum = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j] = True
            i0 = matching[j]
            delta, next_j = np.inf, 0
            for k in range(1, n + 1):
                if not used[k]:
                    current = cost[i0 - 1, k - 1] - u[i0] - v[k]
                    if current < minimum[k]:
                        minimum[k], way[k] = current, j
                    if minimum[k] < delta:
                        delta, next_j = minimum[k], k
            for k in range(n + 1):
                if used[k]:
                    u[matching[k]] += delta
                    v[k] -= delta
                else:
                    minimum[k] -= delta
            j = next_j
            if matching[j] == 0:
                break
        while True:
            previous = way[j]
            matching[j] = matching[previous]
            j = previous
            if j == 0:
                break
    assignment = np.empty(n, dtype=int)
    for j in range(1, n + 1):
        assignment[matching[j] - 1] = j - 1
    return assignment


@dataclass(frozen=True)
class Transition:
    start: np.ndarray
    end: np.ndarray
    duration_s: float

    def reference(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if not math.isfinite(t):
            raise ValueError("reference time must be finite")
        a = np.clip(t / self.duration_s, 0, 1)
        s = 10 * a**3 - 15 * a**4 + 6 * a**5
        ds = (30 * a**2 - 60 * a**3 + 30 * a**4) / self.duration_s
        return self.start + s * (self.end - self.start), ds * (self.end - self.start)


def make_transition(start, end, duration_s: float, config: WorldConfig, max_reference_speed: float = 1.0) -> Transition:
    start = np.array(start, dtype=np.float64, copy=True)
    end = np.array(end, dtype=np.float64, copy=True)
    if start.shape != end.shape:
        raise ValueError("transition endpoints must have matching shapes")
    validate_targets(start, config)
    validate_targets(end, config)
    if not math.isfinite(duration_s) or duration_s <= 0 or not math.isfinite(max_reference_speed) or max_reference_speed <= 0:
        raise ValueError("duration and reference speed limit must be finite and positive")
    delta = end - start
    if np.any(1.875 * np.linalg.norm(delta, axis=1) / duration_s > max_reference_speed + 1e-12):
        raise ValueError("reference speed limit violated")
    for i in range(len(start)):
        for j in range(i):
            relative = start[i] - start[j]
            direction = delta[i] - delta[j]
            squared = np.dot(direction, direction)
            s = np.clip(-np.dot(relative, direction) / squared, 0, 1) if squared else 0.
            if np.linalg.norm(relative + s * direction) < 2 * config.agent_radius_m + config.target_clearance_m - 1e-12:
                raise ValueError("transition target paths violate spacing")
    start.setflags(write=False)
    end.setflags(write=False)
    return Transition(start, end, duration_s)
