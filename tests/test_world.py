from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hive.config import load_world_config
from hive.simulation.world import World, ring_feasible
from hive.simulation.smoke import record_smoke


BASE = load_world_config(Path(__file__).resolve().parents[1] / "configs" / "simulation.toml")


def world(n=1):
    return World(replace(BASE, agent_count=n))


def test_model_mappings_mass_and_axes():
    w = world(2)
    assert w.model.nq == w.model.nv == w.model.nu == 4
    np.testing.assert_allclose(w.model.body_mass[w.body_ids], BASE.agent_mass_kg)
    for i in range(2):
        for axis, vec in (("x", [1, 0, 0]), ("y", [0, 1, 0])):
            joint = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_JOINT, f"{axis}_{i}")
            np.testing.assert_allclose(w.model.jnt_axis[joint], vec)
            actuator = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{axis}_{i}")
            np.testing.assert_allclose(w.model.actuator_ctrlrange[actuator], [-BASE.max_force_n, BASE.max_force_n])
        visual = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_GEOM, f"visual_{i}")
        assert w.model.geom_contype[visual] == w.model.geom_conaffinity[visual] == 0


def test_reset_deterministic_clearance_and_rejection():
    w = world(16)
    a = w.reset(123).positions
    np.testing.assert_array_equal(a, w.reset(123).positions)
    distance = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2)
    assert np.min(distance[np.triu_indices(16, 1)]) >= 2 * BASE.agent_radius_m + BASE.spawn_clearance_m
    with pytest.raises(ValueError):
        w.reset(1, np.zeros((16, 2)))
    with pytest.raises(ValueError):
        world(1).reset(1, [[5, 0]])


def test_stationary_force_and_bounded_motion():
    w = world()
    w.reset(1, [[0, 0]])
    for _ in range(20):
        stationary = w.step_control([[0, 0]])
    np.testing.assert_allclose(stationary.state.positions, [[0, 0]], atol=1e-12)
    result = w.step_control([[100, 100]])
    assert result.state.positions[0, 0] > 0 and result.state.positions[0, 1] > 0
    assert np.linalg.norm(result.clipped_commands[0]) <= BASE.max_speed_m_per_s + 1e-12
    assert np.max(np.linalg.norm(result.forces, axis=2)) <= BASE.max_force_n + 1e-12
    np.testing.assert_allclose(result.state.time, 21 * BASE.control_timestep_s, atol=1e-12)


def test_physical_disturbance_clears_and_reset():
    w = world()
    w.reset(1, [[0, 0]])
    for _ in range(5):  # 0.1 s force window at the default control rate.
        result = w.step_control([[0, 0]], [[10, 0]])
    assert result.state.velocities[0, 0] > 0
    assert np.all(w.data.xfrc_applied == 0)
    speed = result.state.velocities[0, 0]
    for _ in range(10):
        result = w.step_control([[0, 0]])
    assert result.state.velocities[0, 0] < speed
    w.reset(1, [[0, 0]])
    assert w.data.time == 0 and np.all(w.data.xfrc_applied == 0)
    assert np.all(w.data.ctrl == 0)


def test_agent_and_wall_contact_are_real_and_onsets_deduplicated():
    w = world(2)
    w.reset(1, [[-0.3, 0], [0.3, 0]])
    events = []
    for _ in range(100):
        events.extend(w.step_control([[1, 0], [-1, 0]]).contact_onsets)
    assert sum(pair == ("agent_0", "agent_1") for _, pair in events) == 1
    w = world()
    w.reset(1, [[4.8, 0]])
    events = []
    for _ in range(100):
        events.extend(w.step_control([[1, 0]]).contact_onsets)
    assert any("wall_east" in pair for _, pair in events)
    assert w.state().positions[0, 0] < 5


def test_repeated_rollout_and_thirty_seconds_finite():
    w = world(16)
    def rollout():
        initial = w.reset(9).positions
        for tick in range(1500):
            direction = np.array([np.cos(tick * .01), np.sin(tick * .01)]) * .15
            w.step_control(np.tile(direction, (16, 1)))
        return w.state(), initial, [warning.number for warning in w.data.warning]
    (a, initial, warnings), (b, _, warnings_b) = rollout(), rollout()
    np.testing.assert_allclose(a.positions, b.positions, atol=1e-12)
    np.testing.assert_allclose(a.time, 30, atol=1e-9)
    assert np.isfinite(a.positions).all() and np.isfinite(a.velocities).all()
    assert np.mean(np.linalg.norm(a.positions - initial, axis=1)) > .01
    assert all(number == 0 for number in warnings + warnings_b)


def test_ring_feasibility_across_populations():
    for n in (16, 32, 64):
        assert ring_feasible(BASE, n, 4.8)
    assert not ring_feasible(BASE, 128, 4.8)
    with pytest.raises(ValueError):
        ring_feasible(BASE, 1, 1)


def test_bad_command_does_not_advance():
    w = world()
    w.reset(1)
    with pytest.raises(ValueError):
        w.step_control([[float('nan'), 0]])
    assert w.data.time == 0


def test_seeded_moving_rollout_repeats():
    w = world(2)
    def rollout():
        w.reset(27)
        states = []
        for _ in range(100):
            result = w.step_control([[.4, .2], [-.2, .4]])
            states.append(result.state.positions)
        return np.asarray(states)
    np.testing.assert_allclose(rollout(), rollout(), atol=1e-12)


@pytest.mark.parametrize("n", [16, 32, 64, 128])
def test_population_spawn_clearance(n):
    w = world(n)
    positions = w.reset(123).positions
    dist = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    assert np.min(dist[np.triu_indices(n, 1)]) >= 2 * BASE.agent_radius_m + BASE.spawn_clearance_m


def test_infeasible_spawn_fails_explicitly():
    config = replace(BASE, agent_count=2, arena_size_m=.4, spawn_attempts_per_agent=20)
    with pytest.raises(ValueError, match="could not place"):
        World(config).reset(1)


def test_recorded_physics_smoke_round_trip(tmp_path):
    import json
    config = replace(BASE, agent_count=2)
    run = record_smoke(config, 42, .1, tmp_path)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed" and manifest["seed"] == 42
    with np.load(run / "rollout.npz", allow_pickle=False) as data:
        assert data["qpos"].shape == (6, 4)
        assert data["forces"].shape == (5, 4, 2, 2)
        np.testing.assert_allclose(data["timestamps"][-1], .1, atol=1e-12)
        assert np.all(data["positions"][-1, :, 0] > data["positions"][0, :, 0])
        model = mujoco.MjModel.from_xml_path(str(run / "model.xml"))
        replay = mujoco.MjData(model)
        replay.qpos[:] = data["qpos"][-1]
        replay.qvel[:] = data["qvel"][-1]
        mujoco.mj_forward(model, replay)
        np.testing.assert_allclose(replay.qpos.reshape(2, 2), data["positions"][-1])
