import json

import numpy as np
import pytest

from hive import audit_evaluation


def test_shared_archive_is_read_once_but_every_row_is_checked(tmp_path, monkeypatch):
    run = tmp_path / 'evaluation'
    rollout = tmp_path / 'rollout'
    run.mkdir(); rollout.mkdir()
    signature = {'teacher_sha256': 'teacher', 'checkpoint_sha256': {}, 'effective_seeds': [1]}
    (run / 'manifest.json').write_text(json.dumps({'status': 'interrupted', 'episodes_recorded': 2,
        'signature': signature, 'conditions': [{'name': 'a'}, {'name': 'b'}]}))
    saved = {'status': 'completed', 'controller': 'b0', 'seed': 1, 'rollout_sha256': 'hash',
        'contact_count': 0, 'world_config': {'agent_count': 1, 'control_timestep_s': 1.},
        'duration_s': 1., 'initial_assignment': [], 'transition_assignments': [], 'disturbance': None,
        'dynamic': False}
    (rollout / 'manifest.json').write_text(json.dumps(saved))
    (rollout / 'contacts.json').write_text('[]')
    row = {'seed': 1, 'controller': 'b0', 'model_seed': None, 'status': 'completed',
        'run': str(rollout), 'full_rmse_m': 0., 'steady_rmse_m': 0., 'contact_count': 0,
        'collision_free': True, 'agent_contact_count': 0, 'wall_contact_count': 0,
        'success': False, 'completion_time_s': None}
    rows = [{**row, 'condition': 'a'}, {**row, 'condition': 'b'}]
    journal = run / 'episode_metrics.jsonl'
    journal.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    monkeypatch.setattr(audit_evaluation, 'verify_frozen', lambda _: (None, None, 'teacher'))
    calls = []
    monkeypatch.setattr(audit_evaluation, 'sha256', lambda p: calls.append(p) or 'hash')
    arrays = {'time_s': np.array([0., 1.]), 'positions': np.zeros((2, 1, 2)),
        'targets': np.zeros((2, 1, 2)), 'qpos': np.zeros((2, 1)), 'qvel': np.zeros((2, 1)),
        'target_velocities': np.zeros((2, 1, 2)), 'velocities': np.zeros((2, 1, 2))}
    class Recording(dict):
        def __enter__(self): return self
        def __exit__(self, *args): return False
    monkeypatch.setattr(audit_evaluation, 'open_recording', lambda *_: Recording(arrays))
    result = audit_evaluation.audit(run, tmp_path / 'audit', allow_incomplete=True)
    assert result['unique_archives'] == 1 and result['completed'] == 2
    assert calls.count(rollout / 'rollout.npz') == 1
    rows[1]['contact_count'] = 1
    journal.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='contact count mismatch'):
        audit_evaluation.audit(run, tmp_path / 'bad-audit', allow_incomplete=True)
