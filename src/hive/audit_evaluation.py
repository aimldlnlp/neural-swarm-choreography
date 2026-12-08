"""Audit an existing evaluation without changing its recorded evidence."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hive.dataset import sha256, verify_frozen
from hive.metrics import first_hold, formation_metrics, time_rmse
from hive.development import DynamicCriteria, tracking_metrics
from hive.recording import open_recording


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def audit(run: Path, output: Path, allow_incomplete: bool=False):
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (run / 'episode_metrics.jsonl').read_text(encoding='utf-8').splitlines() if line]
    allowed=('completed','interrupted') if allow_incomplete else ('completed',)
    if manifest['status'] not in allowed or len(rows) != manifest['episodes_recorded']:
        raise ValueError('evaluation incomplete or count mismatch')
    _, _, teacher_hash = verify_frozen(Path.cwd())
    if teacher_hash != manifest['signature']['teacher_sha256']:
        raise ValueError('teacher fingerprint mismatch')
    methods = [('b0', None), ('b1', None)]
    for name in manifest['signature']['checkpoint_sha256']:
        controller, seed = name.split('-')
        methods.append((controller, int(seed)))
    expected = {(condition['name'], seed, controller, model_seed)
                for condition in manifest['conditions']
                for seed in manifest['signature']['effective_seeds']
                for controller, model_seed in methods}
    keys, pairings, recovered = set(), {}, []
    frequencies = Counter(row['run'] for row in rows if row['status'] == 'completed')
    duplicates = {}
    for row in rows:
        key = (row['condition'], row['seed'], row['controller'], row['model_seed'])
        if key in keys:
            raise ValueError(f'duplicate episode {key}')
        keys.add(key)
        if row['status'] != 'completed':
            recovered.append({'key': key, 'status': row['status']})
            continue
        path = Path(row['run'])
        cached = duplicates.get(str(path))
        if cached is None:
            saved = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
            if sha256(path / 'rollout.npz') != saved['rollout_sha256']:
                raise ValueError(f'rollout hash mismatch: {path}')
            contacts = json.loads((path / 'contacts.json').read_text(encoding='utf-8'))
            if len(contacts) != saved['contact_count']:
                raise ValueError(f'contact count mismatch: {path}')
            with open_recording(path / 'rollout.npz', saved['world_config']['agent_count']) as z:
                times = z['time_s']; error, achievement = formation_metrics(z['positions'], z['targets'])
                full = time_rmse(times, error, 0, saved['duration_s'])
                paired = (saved['world_config'], saved['initial_assignment'], saved['transition_assignments'],
                          saved['disturbance'], fingerprint(z['qpos'][0]), fingerprint(z['qvel'][0]),
                          fingerprint(z['targets']), fingerprint(z['target_velocities']))
                acceleration = float(np.linalg.norm(np.diff(z['velocities'], axis=0) / saved['world_config']['control_timestep_s'], axis=2).mean())
                segments = ({f'{start}-{start+10}': time_rmse(times, error, start, start+10)
                             for start in range(0, 60, 10)} if saved['dynamic'] else None)
                hold = (error <= .15) & (achievement >= .95)
                completion = first_hold(times, hold)
                checks = {'collision_free': len(contacts) == 0,
                          'agent_contact_count': sum(all(s.startswith('agent_') for s in x['pair']) for x in contacts),
                          'wall_contact_count': sum(any(s.startswith('wall_') for s in x['pair']) for x in contacts),
                          'steady_rmse_m': time_rmse(times, error, max(0, saved['duration_s']-5), saved['duration_s'])}
                if saved['dynamic']:
                    tracking, fraction, success = tracking_metrics(times, error, achievement,
                        saved['world_config']['control_timestep_s'], DynamicCriteria())
                    checks.update(tracking_rmse_m=tracking, tracking_achievement_fraction=fraction,
                                  acquisition_rmse_m=time_rmse(times, error, 0, 10), success=success)
                else:
                    checks.update(success=completion is not None, completion_time_s=completion)
                if saved['disturbance']:
                    event = saved['disturbance']; dt = saved['world_config']['control_timestep_s']
                    onset, end = event['start_tick']*dt, event['end_tick']*dt
                    pre = (times >= onset-2-1e-9) & (times < onset-1e-9)
                    eligible = bool(pre.any() and np.all(hold[pre]))
                    recovery = first_hold(times, hold, start_s=end) if eligible else None
                    checks.update(recovery_eligible=eligible, recovery_success=(recovery is not None if eligible else None),
                                  recovery_time_s=(float(recovery-end) if recovery is not None else None),
                                  post_event_contact_count=sum(x['time_s'] >= onset-1e-9 for x in contacts))
            cached = (saved, len(contacts), full, paired, acceleration, segments, checks)
            if frequencies[row['run']] > 1:
                duplicates[str(path)] = cached
        saved, contact_count, full, paired, acceleration, segments, checks = cached
        if saved['status'] != 'completed' or saved['controller'] != row['controller'] or saved['seed'] != row['seed']:
            raise ValueError(f'rollout identity mismatch: {path}')
        if row['controller'] in ('m1', 'm2'):
            expected_model=manifest['signature']['checkpoint_sha256'][f"{row['controller']}-{row['model_seed']}"]
            if saved['model_sha256'] != expected_model or row['model_sha256'] != expected_model:
                raise ValueError(f'checkpoint identity mismatch: {path}')
        if contact_count != row['contact_count']:
            raise ValueError(f'contact count mismatch: {path}')
        if not np.isclose(full, row['full_rmse_m'], rtol=1e-10, atol=1e-10):
            raise ValueError(f'formation metric mismatch: {path}')
        for name, value in checks.items():
            actual = row.get(name)
            matches = (actual is None and value is None) if actual is None or value is None else (
                np.isclose(actual, value, rtol=1e-10, atol=1e-10) if isinstance(value, float) else actual == value)
            if not matches:
                raise ValueError(f'{name} metric mismatch: {path}')
        if segments is not None:
            recorded = row.get('segment_rmse_m', {})
            if recorded.keys() != segments.keys() or any(not np.isclose(recorded[k], value, rtol=1e-10, atol=1e-10)
                                                        for k, value in segments.items()):
                raise ValueError(f'segment RMSE mismatch: {path}')
        group = (row['condition'], row['seed'])
        if group in pairings and pairings[group] != paired:
            raise ValueError(f'paired condition mismatch: {group}')
        pairings[group] = paired
        item = {'key': key, 'status': 'completed', 'run': str(path), 'full_rmse_m': full,
                'contact_count': contact_count, 'mean_acceleration_m_s2': acceleration}
        if segments is not None:
            item['segment_rmse_m'] = segments
        recovered.append(item)
    if (not allow_incomplete and keys != expected) or (allow_incomplete and not keys.issubset(expected)):
        raise ValueError(f'evaluation key coverage mismatch: {len(expected-keys)} missing, {len(keys-expected)} unexpected')
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'recovered_metrics.jsonl').open('w', encoding='utf-8') as f:
        for item in recovered:
            f.write(json.dumps(item, allow_nan=False) + '\n')
    result = {'status': 'passed' if keys==expected else 'partial', 'rows': len(rows), 'unique_archives': len(frequencies), 'paired_condition_seeds': len(pairings),
              'expected_episode_keys':len(expected), 'missing_episode_keys':len(expected-keys),
              'completed': sum(x['status'] == 'completed' for x in recovered),
              'source_manifest_sha256': sha256(run / 'manifest.json'),
              'source_episode_metrics_sha256': sha256(run / 'episode_metrics.jsonl'),
              'note': 'Checks hashes, contact totals and classes, success, tracking, acquisition, disturbance recovery, full/steady RMSE, and paired initial states, references and assignments; does not reconstruct contact onsets.'}
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-incomplete',action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.output,args.allow_incomplete), indent=2))
