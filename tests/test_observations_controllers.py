from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hive.config import load_world_config
from hive.controllers import ControllerConfig, load_controller_config, local_expert, target_seeking
from hive.observations import ObservationBuilder
from hive.simulation.world import World, WorldState


ROOT = Path(__file__).resolve().parents[1]
WORLD = load_world_config(ROOT / "configs/simulation.toml")
CONTROL = load_controller_config(ROOT / "configs/controllers.toml", WORLD.max_speed_m_per_s)


def make_state(positions, velocities, ids):
    return WorldState(0., np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float), np.asarray(ids, dtype=np.int64))


def test_features_order_ties_masks_frames_and_padding():
    state = make_state([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [2, 0]],
                       [[.1, .2], [1, 0], [0, 1], [-1, 0], [0, -1], [0, 0]], [10, 8, 3, 6, 1, 2])
    targets = np.tile([3., 4.], (6, 1))
    velocities = np.tile([.5, -.5], (6, 1))
    batch = ObservationBuilder(1.5).build(state, targets, velocities)
    assert batch.features.dtype == np.float32 and batch.features.shape == (6, 26)
    np.testing.assert_array_equal(batch.neighbor_ids[0], [1, 3, 6, 8])
    np.testing.assert_allclose(batch.features[0], [.1, .2, 3, 4, .5, -.5,
                                                   0, -1, -1, 0, 0, 1, 1, 0,
                                                   -.1, -1.2, -.1, .8, -1.1, -.2, .9, -.2,
                                                   1, 1, 1, 1], atol=1e-6)
    single = ObservationBuilder(.1).build(state, targets, velocities)
    np.testing.assert_array_equal(single.features[:, 6:], 0)
    np.testing.assert_array_equal(single.neighbor_ids, -1)


def test_physical_and_active_masks():
    state = make_state([[0, 0], [.3, 0], [-.4, 0]], [[0, 0]] * 3, [7, 4, 2])
    batch = ObservationBuilder(1.5).build(state, np.zeros((3, 2)), np.zeros((3, 2)),
                                          active_mask=np.array([True, False, False]),
                                          physical_mask=np.array([True, True, False]))
    np.testing.assert_array_equal(batch.neighbor_ids[0], [4, -1, -1, -1])
    np.testing.assert_array_equal(batch.features[1:], 0)
    with pytest.raises(ValueError, match="physically present"):
        ObservationBuilder(1).build(state, np.zeros((3, 2)), np.zeros((3, 2)),
                                    active_mask=np.array([True, False, True]), physical_mask=np.array([True, True, False]))


def test_permuted_agents_and_boundary_selection():
    state = make_state([[0, 0], [1.5, 0], [1.51, 0]], [[0, 0]] * 3, [9, 2, 1])
    builder = ObservationBuilder(1.5)
    target = np.zeros((3, 2))
    first = builder.build(state, target, target)
    assert first.neighbor_ids[0, 0] == 2 and first.neighbor_ids[0, 1] == -1
    order = [2, 0, 1]
    reordered = make_state(state.positions[order], state.velocities[order], state.agent_ids[order])
    second = builder.build(reordered, target, target)
    np.testing.assert_array_equal(first.features[0], second.features[1])
    np.testing.assert_array_equal(first.neighbor_ids[0], second.neighbor_ids[1])


def test_controller_formula_and_bounds():
    x = np.zeros((1, 26), dtype=np.float32)
    x[0, 2:6] = [1, 0, .1, 0]
    x[0, 6:8] = [.3, 0]
    x[0, 14:16] = [.2, .1]
    x[0, 22] = 1
    np.testing.assert_allclose(target_seeking(x, CONTROL), [[1.1, 0]], atol=1e-6)
    np.testing.assert_allclose(local_expert(x, CONTROL), [[1.1 - 1/3 + .02, .01]], atol=1e-6)
    x[0, 2:4] = [100, 100]
    for predict in (target_seeking, local_expert):
        output = predict(x, CONTROL)
        assert output.dtype == np.float32 and np.isfinite(output).all()
        assert np.linalg.norm(output[0]) <= WORLD.max_speed_m_per_s + 1e-6


def test_coincident_neighbor_rejected_and_padding_validated():
    x = np.zeros((1, 26), dtype=np.float32)
    x[0, 22] = 1
    with pytest.raises(ValueError, match="degenerate coincident"):
        local_expert(x, CONTROL)
    x[0, 22] = 0
    x[0, 6] = .3
    with pytest.raises(ValueError, match="zero padded"):
        target_seeking(x, CONTROL)
    x[0, 22] = .5
    with pytest.raises(ValueError, match="binary"):
        local_expert(x, CONTROL)


def test_target_seeking_and_expert_on_real_physics():
    for controller in (target_seeking, local_expert):
        world = World(replace(WORLD, agent_count=1))
        world.reset(1, [[0, 0]])
        builder = ObservationBuilder(WORLD.sensing_radius_m)
        target = np.array([[1., .5]])
        for _ in range(250):
            obs = builder.build(world.state(), target, np.zeros((1, 2)))
            result = world.step_control(controller(obs.features, CONTROL))
        assert np.linalg.norm(result.state.positions[0] - target[0]) < .05
        assert all(w.number == 0 for w in world.data.warning)


def test_local_expert_repels_neighbors_in_real_physics():
    world = World(replace(WORLD, agent_count=2))
    initial = np.array([[-.15, 0], [.15, 0]])
    world.reset(1, initial)
    builder = ObservationBuilder(WORLD.sensing_radius_m)
    for _ in range(20):
        obs = builder.build(world.state(), initial, np.zeros((2, 2)))
        result = world.step_control(local_expert(obs.features, CONTROL))
    assert np.linalg.norm(result.state.positions[1] - result.state.positions[0]) > .3
    assert np.isfinite(result.state.positions).all()


def test_invalid_schema_and_duplicate_ids():
    with pytest.raises(ValueError, match="exactly four"):
        ObservationBuilder(1.5, 3)
    state = make_state([[0, 0], [1, 0]], [[0, 0], [0, 0]], [1, 1])
    with pytest.raises(ValueError, match="unique"):
        ObservationBuilder(1).build(state, np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        ControllerConfig(max_speed_m_per_s=0)


def test_batched_controller_outputs_finite_and_bounded():
    rng = np.random.default_rng(41)
    positions = rng.uniform(-4, 4, (32, 2))
    velocities = rng.uniform(-1, 1, (32, 2))
    state = make_state(positions, velocities, np.arange(32))
    features = ObservationBuilder(1.5).build(state, -positions, np.zeros((32, 2))).features
    for controller in (target_seeking, local_expert):
        output = controller(features, CONTROL)
        assert output.shape == (32, 2) and np.isfinite(output).all()
        assert np.all(np.linalg.norm(output, axis=1) <= CONTROL.max_speed_m_per_s + 1e-6)
        individual = np.concatenate([controller(features[i:i+1], CONTROL) for i in range(32)])
        np.testing.assert_allclose(output, individual, atol=1e-7)
