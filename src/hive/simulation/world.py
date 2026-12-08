"""Fixed-step MuJoCo world with bounded velocity servo and physical contacts."""
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from hive.config import WorldConfig


def clip_norm(values: np.ndarray, maximum: float) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values * np.minimum(1.0, maximum / np.maximum(norms, 1e-300))


def ring_feasible(config: WorldConfig, count: int, radius: float) -> bool:
    if count < 2 or radius <= 0 or not math.isfinite(radius):
        raise ValueError("ring requires at least two slots and a finite positive radius")
    return (radius + config.agent_radius_m + config.target_clearance_m <= config.arena_size_m / 2
            and 2 * radius * math.sin(math.pi / count) >= 2 * config.agent_radius_m + config.target_clearance_m)


def make_mjcf(config: WorldConfig) -> str:
    half = config.arena_size_m / 2
    height = config.agent_height_m
    radius = config.agent_radius_m
    mass = config.agent_mass_kg
    inertia_xy = mass * (3 * radius**2 + height**2) / 12
    inertia_z = mass * radius**2 / 2
    walls = []
    for name, x, y, sx, sy in (("east", half + .1, 0, .1, half + .2), ("west", -half - .1, 0, .1, half + .2),
                                ("north", 0, half + .1, half + .2, .1), ("south", 0, -half - .1, half + .2, .1)):
        walls.append(f'<geom name="wall_{name}" type="box" pos="{x} {y} {height / 2}" size="{sx} {sy} {height}"/>')
    bodies, actuators = [], []
    for i in range(config.agent_count):
        bodies.append(f'''<body name="agent_{i}" pos="0 0 {height / 2}">
          <inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia_xy} {inertia_xy} {inertia_z}"/>
          <joint name="x_{i}" type="slide" axis="1 0 0" damping="{config.joint_damping_ns_per_m}"/>
          <joint name="y_{i}" type="slide" axis="0 1 0" damping="{config.joint_damping_ns_per_m}"/>
          <geom name="collision_{i}" type="cylinder" size="{radius} {height / 2}"/>
          <geom name="visual_{i}" type="cylinder" size="{radius * .8} {height * .51}" contype="0" conaffinity="0" mass="0" rgba="0.19 0.23 0.27 1"/>
        </body>''')
        for axis in ("x", "y"):
            actuators.append(f'<motor name="motor_{axis}_{i}" joint="{axis}_{i}" gear="1" ctrllimited="true" ctrlrange="{-config.max_force_n} {config.max_force_n}"/>')
    return f'''<mujoco model="planar_swarm"><compiler angle="radian"/><option timestep="{config.physics_timestep_s}" gravity="0 0 -9.81"/><worldbody>{''.join(walls)}{''.join(bodies)}</worldbody><actuator>{''.join(actuators)}</actuator></mujoco>'''


def _id(model, kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise ValueError(f"MuJoCo object not found: {name}")
    return result


@dataclass(frozen=True)
class WorldState:
    time: float
    positions: np.ndarray
    velocities: np.ndarray
    agent_ids: np.ndarray


@dataclass(frozen=True)
class StepResult:
    state: WorldState
    clipped_commands: np.ndarray
    forces: np.ndarray
    contact_onsets: tuple


class World:
    def __init__(self, config: WorldConfig):
        self.config = config
        self.xml = make_mjcf(config)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        n = config.agent_count
        joints = np.array([[_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{axis}_{i}") for axis in ("x", "y")] for i in range(n)])
        self.qpos_ids = self.model.jnt_qposadr[joints]
        self.qvel_ids = self.model.jnt_dofadr[joints]
        self.actuator_ids = np.array([[_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{axis}_{i}") for axis in ("x", "y")] for i in range(n)])
        self.body_ids = np.array([_id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"agent_{i}") for i in range(n)])
        self.geom_labels = {_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"collision_{i}"): f"agent_{i}" for i in range(n)}
        self.geom_labels.update({_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"wall_{side}"): f"wall_{side}" for side in ("east", "west", "north", "south")})
        self.substeps = round(config.control_timestep_s / config.physics_timestep_s)
        self._contacts = set()

    def reset(self, seed: int, initial_positions=None) -> WorldState:
        c = self.config
        limit = c.arena_size_m / 2 - c.agent_radius_m - c.spawn_clearance_m
        spacing = 2 * c.agent_radius_m + c.spawn_clearance_m
        if limit <= 0:
            raise ValueError("arena cannot accommodate spawn clearance")
        if initial_positions is None:
            rng = np.random.default_rng(seed)
            positions = []
            for _ in range(c.agent_count):
                for _ in range(c.spawn_attempts_per_agent):
                    candidate = rng.uniform(-limit, limit, 2)
                    if all(np.linalg.norm(candidate - other) >= spacing for other in positions):
                        positions.append(candidate)
                        break
                else:
                    raise ValueError("could not place agents with required spawn clearance")
            positions = np.asarray(positions)
        else:
            positions = np.asarray(initial_positions, dtype=np.float64)
            if positions.shape != (c.agent_count, 2) or not np.isfinite(positions).all() or np.any(np.abs(positions) > limit):
                raise ValueError("invalid initial positions or wall clearance")
            if any(np.linalg.norm(positions[i] - positions[j]) < spacing for i in range(c.agent_count) for j in range(i)):
                raise ValueError("initial positions violate spawn clearance")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_ids] = positions
        mujoco.mj_forward(self.model, self.data)
        self._contacts.clear()
        return self.state()

    def state(self) -> WorldState:
        return WorldState(float(self.data.time), self.data.qpos[self.qpos_ids].copy(),
                          self.data.qvel[self.qvel_ids].copy(), np.arange(self.config.agent_count, dtype=np.int32))

    def _contact_pairs(self):
        pairs = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist <= 0 and contact.geom1 in self.geom_labels and contact.geom2 in self.geom_labels:
                pairs.add(tuple(sorted((self.geom_labels[contact.geom1], self.geom_labels[contact.geom2]))))
        return pairs

    def step_control(self, commands, external_forces=None) -> StepResult:
        c = self.config
        command = np.asarray(commands, dtype=np.float64)
        if command.shape != (c.agent_count, 2) or not np.isfinite(command).all():
            raise ValueError("commands must be finite with shape [agent_count, 2]")
        external = np.zeros_like(command) if external_forces is None else np.asarray(external_forces, dtype=np.float64)
        if external.shape != command.shape or not np.isfinite(external).all():
            raise ValueError("external forces must be finite with shape [agent_count, 2]")
        command = clip_norm(command, c.max_speed_m_per_s)
        forces, onsets = [], []
        try:
            self.data.xfrc_applied[self.body_ids, :2] = external
            for _ in range(self.substeps):
                force = clip_norm(c.servo_gain_ns_per_m * (command - self.data.qvel[self.qvel_ids]), c.max_force_n)
                self.data.ctrl[self.actuator_ids] = force
                mujoco.mj_step(self.model, self.data)
                forces.append(force.copy())
                contacts = self._contact_pairs()
                onsets.extend((float(self.data.time), pair) for pair in sorted(contacts - self._contacts))
                self._contacts = contacts
        finally:
            self.data.xfrc_applied[self.body_ids] = 0
        return StepResult(self.state(), command.copy(), np.asarray(forces), tuple(onsets))
