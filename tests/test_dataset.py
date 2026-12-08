from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hive.config import load_world_config
from hive.controllers import load_controller_config, local_expert
from hive.dataset import collect_episode, fit_scaler, normalize, load_spec, verify_frozen
from hive.observations import ObservationBuilder
from hive.simulation.world import World


ROOT = Path(__file__).resolve().parents[1]


def test_scaler_uses_only_valid_neighbor_entries_and_keeps_padding():
    x = np.zeros((3,26),dtype=np.float32)
    x[:,0] = [1,2,3]
    x[:2,22] = 1
    x[:2,6] = [2,4]
    mean,std = fit_scaler(x,1e-6)
    assert mean[0] == 2 and mean[6] == 3 and std[6] == 1
    normalized = normalize(x,mean,std)
    np.testing.assert_array_equal(normalized[:,22:],x[:,22:])
    assert normalized[2,6] == 0
    np.testing.assert_allclose(normalized[:2,6],[-1,1])


def test_observations_and_expert_labels_align_at_first_tick():
    config = replace(load_world_config(ROOT/'configs/simulation.toml'),agent_count=2)
    control = load_controller_config(ROOT/'configs/controllers.toml',config.max_speed_m_per_s)
    data,meta = collect_episode(config,control,1000,'ring',False,False,1,.04)
    assert data['features'].shape == (4,26) and meta['rows'] == 4
    np.testing.assert_allclose(data['labels'],local_expert(data['features'],control))
    np.testing.assert_allclose(data['time_s'],[0,0,.02,.02],atol=1e-12)
    np.testing.assert_array_equal(data['agent_id'],[0,1,0,1])
    state = World(config).reset(1000)
    np.testing.assert_allclose(data['features'][:2,:2],state.velocities)


def test_frozen_versions_and_disjoint_seed_configuration():
    world,control,digest = verify_frozen(ROOT)
    spec=load_spec(ROOT/'configs/dataset.toml')
    assert len(digest)==64 and world.max_speed_m_per_s == control.max_speed_m_per_s
    assert len(spec['train_seeds'])>=20 and len(spec['validation_seeds'])>=5 and len(spec['test_seeds'])>=5
