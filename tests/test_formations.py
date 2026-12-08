import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hive.config import load_world_config
from hive.controllers import load_controller_config, target_seeking
from hive.development import DynamicCriteria, load_validation_config, run_episode, run_choreography, tracking_metrics
from hive.acquisition_study import ideal_acquisition_bound
from hive.formations import assign_targets, formation, make_transition, validate_targets


CONFIG = load_world_config(Path(__file__).resolve().parents[1] / "configs/simulation.toml")


@pytest.mark.parametrize("family", ["ring", "spiral", "grid", "ellipse", "flower", "infinity", "double_spiral"])
def test_formation_is_finite_and_spaced(family):
    points = formation(family, 16)
    assert points.shape == (16, 2) and np.isfinite(points).all()
    validate_targets(points, CONFIG)


def test_assignment_is_optimal_deterministic_and_unique():
    rng = np.random.default_rng(9)
    positions, targets = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    assignment = assign_targets(positions, targets)
    cost = lambda order: np.linalg.norm(positions - targets[list(order)], axis=1).sum()
    assert cost(assignment) == pytest.approx(min(cost(order) for order in itertools.permutations(range(5))))
    assert len(set(assignment)) == 5
    np.testing.assert_array_equal(assign_targets(positions, targets), assignment)
    cubic = assign_targets(positions, targets, distance_power=3)
    cubic_cost = lambda order: np.sum(np.linalg.norm(positions - targets[list(order)], axis=1) ** 3)
    assert cubic_cost(cubic) == pytest.approx(min(cubic_cost(order) for order in itertools.permutations(range(5))))
    with pytest.raises(ValueError):
        assign_targets(positions, targets, distance_power=2)


def test_transition_endpoints_velocities_and_spacing():
    start, end = formation("ring", 16), formation("spiral", 16)
    end = end[assign_targets(start, end)]
    transition = make_transition(start, end, 10, CONFIG)
    for t in np.linspace(0, 10, 101):
        p, v = transition.reference(t)
        validate_targets(p, CONFIG)
        assert np.max(np.linalg.norm(v, axis=1)) <= 1 + 1e-12
    np.testing.assert_allclose(transition.reference(0)[0], start)
    np.testing.assert_allclose(transition.reference(10)[0], end)
    np.testing.assert_allclose(transition.reference(0)[1], 0)
    np.testing.assert_allclose(transition.reference(10)[1], 0)
    t = 4.3
    finite_difference = (transition.reference(t + 1e-5)[0] - transition.reference(t - 1e-5)[0]) / 2e-5
    np.testing.assert_allclose(transition.reference(t)[1], finite_difference, atol=1e-9)


def test_reject_crossing_over_speed_and_impossible_ring():
    start = np.array([[-1., 0], [1., 0]])
    with pytest.raises(ValueError, match="spacing"):
        make_transition(start, start[::-1], 10, CONFIG)
    with pytest.raises(ValueError, match="speed"):
        make_transition(start, start + [1, 0], 1, CONFIG)
    with pytest.raises(ValueError, match="spacing"):
        validate_targets(formation("ring", 128), CONFIG)


def test_conditional_ideal_bound_and_invalid_assumptions():
    p = np.array([[0., 0.], [3., 0.]])
    targets = np.array([[1., 0.], [4., 0.]])
    bound, assignment = ideal_acquisition_bound(p, targets, 1., 5., 10.)
    assert bound == pytest.approx(np.sqrt(1 / 30))
    np.testing.assert_array_equal(assignment, [0, 1])
    with pytest.raises(ValueError, match="fit"):
        ideal_acquisition_bound(p, targets, .1, 5., 10.)


def test_development_episode_records_transition_and_success_rule():
    control = load_controller_config(Path(__file__).resolve().parents[1] / "configs/controllers.toml", CONFIG.max_speed_m_per_s)
    result = run_episode(replace(CONFIG, agent_count=4), control, "ring", 1, "spiral")
    assert result["status"] == "completed" and len(result["transition_slot_assignment"]) == 4
    times, achievements = np.asarray(result["times_s"]), np.asarray(result["achievement"])
    expected = result["episode_rmse_m"] <= .25 and np.all(achievements[times >= times[-1] - 2 - 1e-9] >= .95)
    assert result["success"] == bool(expected)
    assert result["completion_time_s"] is None


def test_full_choreography_records_six_segments_and_assignments():
    control = load_controller_config(Path(__file__).resolve().parents[1] / "configs/controllers.toml", CONFIG.max_speed_m_per_s)
    result = run_choreography(CONFIG, control, 1, instrument_acquisition=True)
    assert result["status"] == "completed"
    assert len(result["segment_rmse_m"]) == 6
    assert len(result["transition_assignments"]) == 4
    assert result["times_s"][-1] == pytest.approx(60.)
    assert result["full_episode_rmse_target_met"] == (result["episode_rmse_m"] <= .25)
    assert result["tracking_success"] == (result["tracking_rmse_m"] <= .25 and result["tracking_achievement_time_fraction"] >= .95)
    assert not any(result["warnings"])
    trace = result["acquisition_trace"]
    assert trace["positions"].shape == (501, 16, 2)
    assert trace["forces"].shape == (500, 4, 16, 2)
    errors = np.linalg.norm(trace["positions"] - trace["targets"], axis=2)
    np.testing.assert_allclose(np.sqrt(np.mean(errors**2, axis=1)), result["rmse_m"][:501], atol=1e-12)
    assert np.max(np.linalg.norm(trace["forces"], axis=3)) <= CONFIG.max_force_n + 1e-12


def test_tracking_metrics_boundaries_and_missing_samples():
    criteria = DynamicCriteria(tracking_start_s=0, tracking_end_s=10)
    times = np.arange(21) * .5
    errors = np.full(21, .2)
    achievement = np.ones(21)
    achievement[0] = 0
    rmse, fraction, success = tracking_metrics(times, errors, achievement, .5, criteria)
    assert rmse == pytest.approx(.2) and fraction == pytest.approx(.95) and success
    achievement[1] = 0
    assert not tracking_metrics(times, errors, achievement, .5, criteria)[2]
    errors[:] = .3
    assert not tracking_metrics(times, errors, np.ones(21), .5, criteria)[2]
    with pytest.raises(ValueError, match="fully observed"):
        tracking_metrics(times[:-1], errors[:-1], achievement[:-1], .5, criteria)
    with pytest.raises(ValueError, match="uniformly timed"):
        tracking_metrics(times[[0, 2, 3]], errors[:3], achievement[:3], .5, criteria)


def test_prespecified_validation_settings():
    criteria, seeds = load_validation_config(Path(__file__).resolve().parents[1] / "configs/development_validation.toml")
    assert seeds == [21, 22, 23, 24, 25]
    assert (criteria.tracking_start_s, criteria.tracking_end_s) == (10, 60)
    assert criteria.required_time_fraction == .95


def test_classical_controllers_use_same_reference_assignments():
    control = load_controller_config(Path(__file__).resolve().parents[1] / "configs/controllers.toml", CONFIG.max_speed_m_per_s)
    first = run_choreography(CONFIG, control, 21)
    second = run_choreography(CONFIG, control, 21, predict=target_seeking)
    assert first["initial_assignment"] == second["initial_assignment"]
    assert first["transition_assignments"] == second["transition_assignments"]
