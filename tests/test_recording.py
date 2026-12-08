import json
from pathlib import Path

import numpy as np
import pytest

from hive.recording import open_recording


def test_compact_reader_reconstructs_exact_planar_arrays(tmp_path):
    path=tmp_path/'rollout.npz'
    positions=np.arange(24,dtype=np.float64).reshape(3,4,2)
    velocities=positions/7
    np.savez_compressed(path,qpos=positions.reshape(3,8),qvel=velocities.reshape(3,8))
    with open_recording(path,4) as data:
        np.testing.assert_array_equal(data['positions'],positions)
        np.testing.assert_array_equal(data['velocities'],velocities)


def test_compact_reader_rejects_incompatible_state_shape(tmp_path):
    path=tmp_path/'rollout.npz'
    np.savez_compressed(path,qpos=np.zeros((3,7)))
    with open_recording(path,4) as data:
        with pytest.raises(ValueError,match='state shape'):
            _=data['positions']


def test_interrupted_recording_preserves_manifest(tmp_path,monkeypatch):
    import hive.rollout as rollout
    from hive.config import load_world_config
    from hive.controllers import load_controller_config
    root=Path(__file__).resolve().parents[1]
    world=load_world_config(root/'configs/simulation.toml')
    control=load_controller_config(root/'configs/controllers.toml',world.max_speed_m_per_s)
    monkeypatch.setattr(rollout,'check_limits',lambda _:None)
    monkeypatch.setattr(rollout,'verify_frozen',lambda _:(world,control,'teacher'))
    def interrupted(_):raise KeyboardInterrupt()
    monkeypatch.setattr(rollout,'World',interrupted)
    with pytest.raises(KeyboardInterrupt):rollout.record_rollout(tmp_path,'b1',4000,None,mode='compact')
    run=next(tmp_path.glob('rollout-*'))
    manifest=json.loads((run/'manifest.json').read_text())
    assert manifest['status']=='interrupted' and manifest['error'].startswith('KeyboardInterrupt')
    assert not (run/'manifest.json.tmp').exists()
