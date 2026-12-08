"""Episode-isolated expert demonstrations; no rendering or learned model."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import tomllib
import uuid

import mujoco
import numpy as np

from hive.config import load_world_config
from hive.controllers import load_controller_config, local_expert
from hive.formations import assign_targets, formation, make_transition, validate_targets
from hive.freeze import verify_teacher_snapshot
from hive.observations import ObservationBuilder
from hive.resources import check_limits
from hive.simulation.world import World


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_spec(path: Path) -> dict:
    with Path(path).open('rb') as file:
        spec = tomllib.load(file)
    if spec.get('schema_version') != 1 or type(spec.get('sample_stride')) is not int or spec['sample_stride'] < 1:
        raise ValueError('invalid dataset schema or sampling stride')
    names = ('train_seeds', 'validation_seeds', 'test_seeds', 'development_seeds', 'evaluation_seeds')
    groups = [spec.get(name) for name in names]
    if any(not isinstance(group, list) or not group or any(type(x) is not int or x < 0 for x in group) or len(set(group)) != len(group) for group in groups):
        raise ValueError('seed groups must contain unique nonnegative integers')
    if sum(map(len, groups)) != len(set(x for group in groups for x in group)):
        raise ValueError('dataset, development and evaluation seeds must be disjoint')
    if not np.isfinite(spec.get('duration_s', 0)) or spec['duration_s'] != 30.0 or not 0 < spec.get('normalization_epsilon', 0) < 1:
        raise ValueError('invalid duration or normalization epsilon')
    return spec


def verify_frozen(root: Path):
    root = Path(root)
    path = root / 'configs/teacher_freeze.json'
    verify_teacher_snapshot(path, root)
    snapshot = json.loads(path.read_text(encoding='utf-8'))
    world = load_world_config(root / 'configs/simulation.toml')
    control = load_controller_config(root / 'configs/controllers.toml', world.max_speed_m_per_s)
    if asdict(world) != snapshot['world_config'] or asdict(control) != snapshot['teacher_config']:
        raise ValueError('effective teacher/world configuration differs from frozen settings')
    if snapshot['versions'] != {'python': platform.python_version(), 'numpy': np.__version__, 'mujoco': mujoco.__version__}:
        raise ValueError('runtime versions differ from frozen teacher')
    for prefix in ('static_transition', 'dynamic'):
        file = root / snapshot['evidence'][prefix + '_run'] / 'episodes.jsonl'
        if not file.is_file() or sha256(file) != snapshot['evidence'][prefix + '_sha256']:
            raise ValueError(f'frozen teacher validation evidence missing or changed: {prefix}')
    return world, control, sha256(path)


def collect_episode(world_config, control, seed: int, family: str, dynamic: bool, perturb: bool, stride: int, duration_s: float):
    world = World(world_config)
    state = world.reset(seed)
    slots = formation(family, world_config.agent_count)
    validate_targets(slots, world_config)
    assignment = assign_targets(state.positions, slots)
    target = slots[assignment]
    transition = None
    if dynamic:
        next_family = {'ring':'spiral', 'spiral':'ellipse', 'ellipse':'grid', 'grid':'ring'}[family]
        next_slots = formation(next_family, world_config.agent_count)
        validate_targets(next_slots, world_config)
        slot_map = assign_targets(slots, next_slots)
        transition = make_transition(target, next_slots[slot_map][assignment], 10., world_config)
    builder = ObservationBuilder(world_config.sensing_radius_m, world_config.neighbor_count)
    rng = np.random.default_rng(seed + 700000)
    ids = rng.choice(world_config.agent_count, size=max(1, round(world_config.agent_count * .25)), replace=False)
    angles = rng.uniform(0, 2 * np.pi, len(ids))
    force = np.zeros((world_config.agent_count, 2), dtype=np.float64)
    force[ids] = (world_config.agent_mass_kg * .5 / .1) * np.column_stack((np.cos(angles), np.sin(angles)))
    ticks = round(duration_s / world_config.control_timestep_s)
    obs, labels, timestamps, agent_ids, ticks_saved, events = [], [], [], [], [], []
    for tick in range(ticks):
        state = world.state()
        current, velocity = (target, np.zeros_like(target)) if transition is None or tick * world_config.control_timestep_s < 10 else transition.reference(tick * world_config.control_timestep_s - 10)
        batch = builder.build(state, current, velocity)
        command = local_expert(batch.features, control)
        if tick % stride == 0:
            obs.append(batch.features.copy())
            labels.append(command.copy())
            timestamps.append(np.full(world_config.agent_count, state.time))
            agent_ids.append(state.agent_ids.copy())
            ticks_saved.append(np.full(world_config.agent_count, tick, dtype=np.int32))
        t = tick * world_config.control_timestep_s
        disturbance = perturb and 15 <= t < 15.1 - 1e-9
        result = world.step_control(command, force if disturbance else None)
        events.extend({'time_s': time, 'pair': pair} for time, pair in result.contact_onsets)
        if not np.isfinite(result.state.positions).all() or not np.isfinite(result.state.velocities).all():
            raise RuntimeError('non-finite MuJoCo state')
    arrays = {'features': np.concatenate(obs).astype(np.float32), 'labels': np.concatenate(labels).astype(np.float32),
              'time_s': np.concatenate(timestamps), 'agent_id': np.concatenate(agent_ids), 'tick': np.concatenate(ticks_saved)}
    metadata = {'seed': seed, 'family': family, 'dynamic': dynamic, 'disturbance': perturb, 'disturbance_agent_ids': ids.tolist() if perturb else [],
                'disturbance_forces_n': force[ids].tolist() if perturb else [], 'assignment': assignment.tolist(),
                'contacts': events, 'warnings': [int(w.number) for w in world.data.warning], 'rows': len(arrays['features'])}
    return arrays, metadata


def fit_scaler(features: np.ndarray, epsilon: float):
    mean, std = np.zeros(26, dtype=np.float32), np.ones(26, dtype=np.float32)
    for j in range(22):
        mask = np.ones(len(features), dtype=bool) if j < 6 else features[:, 22 + ((j - 6) // 2 if j < 14 else (j - 14) // 2)] == 1
        values = features[mask, j].astype(np.float64)
        if len(values):
            mean[j] = values.mean()
            sigma = values.std()
            std[j] = sigma if sigma >= epsilon else 1.
    return mean, std


def normalize(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = (features - mean) / std
    for j in range(4):
        invalid = features[:, 22+j] == 0
        x[invalid, 6+2*j:8+2*j] = 0
        x[invalid, 14+2*j:16+2*j] = 0
    x[:, 22:26] = features[:, 22:26]
    return x.astype(np.float32)


def generate(mission: Path, profile: str, existing: Path | None = None) -> Path:
    root = Path.cwd()
    check_limits(mission)
    world_config, control, teacher_hash = verify_frozen(root)
    spec = load_spec(root / 'configs/dataset.toml')
    if profile not in ('smoke', 'full'):
        raise ValueError('profile must be smoke or full')
    groups = {name: spec[name+'_seeds'][:1] if profile == 'smoke' else spec[name+'_seeds'] for name in ('train','validation','test')}
    duration = 2.0 if profile == 'smoke' else spec['duration_s']
    mission = Path(mission)
    run = Path(existing) if existing else mission / ('dataset-' + profile + '-' + uuid.uuid4().hex)
    if existing:
        manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        if manifest['teacher_sha256'] != teacher_hash or manifest['spec'] != spec or manifest['groups'] != groups or manifest['profile'] != profile:
            raise ValueError('resume configuration does not match existing dataset')
    else:
        run.mkdir()
        manifest = {'schema_version':1, 'profile':profile, 'status':'running', 'created_utc':datetime.now(timezone.utc).isoformat(),
                    'teacher_sha256':teacher_hash, 'spec':spec, 'groups':groups, 'world_config':asdict(world_config), 'teacher_config':asdict(control),
                    'effective_duration_s':duration, 'versions':{'python':platform.python_version(),'numpy':np.__version__,'mujoco':mujoco.__version__},'command':sys.argv,'episodes':[]}
    def save():
        (run/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save()
    families = ('ring','spiral','ellipse','grid')
    start = time.perf_counter()
    try:
        for split, seeds in groups.items():
            for index, seed in enumerate(seeds):
                check_limits(mission)
                episode_id = f'{split}-{seed}'
                prior = next((e for e in manifest['episodes'] if e['episode_id'] == episode_id and e['status'] == 'completed'), None)
                if prior is not None:
                    if sha256(run/prior['file']) != prior['sha256']:
                        raise ValueError(f'corrupt resumed episode: {episode_id}')
                    continue
                family = families[index % len(families)]
                try:
                    arrays, metadata = collect_episode(world_config, control, seed, family, profile=='full' and index%2==1, profile=='full' and index%4==2, spec['sample_stride'], duration)
                    if any(metadata['warnings']):
                        raise RuntimeError(f"MuJoCo warnings: {metadata['warnings']}")
                    filename = episode_id + '.npz'
                    np.savez_compressed(run/filename, **arrays)
                    metadata.update({'episode_id':episode_id, 'split':split, 'file':filename, 'sha256':sha256(run/filename), 'status':'completed'})
                except Exception as exc:
                    metadata = {'episode_id':episode_id,'seed':seed,'family':family,'split':split,'status':'failed','error':f'{type(exc).__name__}: {exc}'}
                    manifest['episodes'].append(metadata); save()
                    raise
                manifest['episodes'].append(metadata); save()
        training = []
        for e in manifest['episodes']:
            if e['split']=='train' and e['status']=='completed':
                with np.load(run/e['file'], allow_pickle=False) as data:
                    training.append(data['features'])
        mean, std = fit_scaler(np.concatenate(training), spec['normalization_epsilon'])
        np.savez_compressed(run/'scaler.npz', mean=mean, std=std)
        digest = hashlib.sha256()
        for e in sorted((e for e in manifest['episodes'] if e['status']=='completed'), key=lambda e:e['episode_id']):
            digest.update((e['episode_id'] + ':' + e['sha256']).encode())
        digest.update(sha256(run/'scaler.npz').encode())
        manifest['dataset_sha256'] = digest.hexdigest()
        manifest['scaler_sha256'] = sha256(run/'scaler.npz')
        manifest['elapsed_seconds'] = time.perf_counter()-start
        manifest['status'] = 'completed'
    except Exception as exc:
        manifest['status']='failed'; manifest['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        save()
    return run


def validate_dataset(run: Path) -> dict:
    run = Path(run)
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'completed':
        raise ValueError('dataset generation did not complete')
    spec = manifest['spec']
    from hive.controllers import ControllerConfig
    control = ControllerConfig(**manifest['teacher_config'])
    groups = manifest['groups']
    if sum(map(len, groups.values())) != len(set(s for values in groups.values() for s in values)):
        raise ValueError('split seed overlap')
    completed = [e for e in manifest['episodes'] if e['status'] == 'completed']
    if len(completed) != sum(map(len, groups.values())) or len({e['episode_id'] for e in completed}) != len(completed):
        raise ValueError('missing or duplicate completed episode')
    training, rows = [], {}
    digest = hashlib.sha256()
    for e in sorted(completed, key=lambda e:e['episode_id']):
        if e['seed'] not in groups[e['split']] or e['family'] not in ('ring','spiral','ellipse','grid'):
            raise ValueError('episode seed or family is inconsistent')
        if sha256(run/e['file']) != e['sha256']:
            raise ValueError('episode digest mismatch')
        digest.update((e['episode_id'] + ':' + e['sha256']).encode())
        with np.load(run/e['file'], allow_pickle=False) as data:
            x, y, tick, ids, timestamps = (data[k] for k in ('features','labels','tick','agent_id','time_s'))
            n = len(x)
            if x.shape != (n,26) or y.shape != (n,2) or any(a.shape != (n,) for a in (tick,ids,timestamps)) or n != e['rows']:
                raise ValueError('dataset shapes mismatch')
            if not all(np.isfinite(a).all() for a in (x,y,timestamps)) or not np.isin(x[:,22:26],(0,1)).all():
                raise ValueError('non-finite data or invalid mask')
            if not np.allclose(timestamps, tick * manifest['world_config']['control_timestep_s'], atol=1e-9):
                raise ValueError('observation timestamps misaligned')
            agents = manifest['world_config']['agent_count']
            if n % agents or not np.array_equal(ids.reshape(-1, agents), np.tile(np.arange(agents), (n//agents,1))):
                raise ValueError('agent batch ordering invalid')
            expected_ticks = np.arange(0, round(manifest['effective_duration_s']/manifest['world_config']['control_timestep_s']), spec['sample_stride'])
            if not np.array_equal(tick.reshape(-1,agents), np.repeat(expected_ticks[:,None], agents, axis=1)):
                raise ValueError('missing, duplicated, or misordered ticks')
            if np.any(tick % spec['sample_stride'] != 0) or not np.allclose(y, local_expert(x,control), atol=2e-7, rtol=1e-6):
                raise ValueError('labels do not match frozen expert or sampling schedule')
            if np.any(np.linalg.norm(y,axis=1) > control.max_speed_m_per_s + 1e-6):
                raise ValueError('expert speed limit violated')
            if e['split']=='train': training.append(x.copy())
            rows[e['split']] = rows.get(e['split'],0) + n
    with np.load(run/'scaler.npz',allow_pickle=False) as data:
        mean, std = data['mean'], data['std']
    expected_mean, expected_std = fit_scaler(np.concatenate(training),spec['normalization_epsilon'])
    if not np.array_equal(mean,expected_mean) or not np.array_equal(std,expected_std) or sha256(run/'scaler.npz') != manifest['scaler_sha256']:
        raise ValueError('scaler is not the train-only scaler')
    digest.update(manifest['scaler_sha256'].encode())
    if digest.hexdigest() != manifest['dataset_sha256']:
        raise ValueError('dataset fingerprint mismatch')
    return {'status':'passed', 'profile':manifest['profile'], 'rows':rows, 'episodes':len(completed),
            'previous_failed_attempts':sum(e['status']=='failed' for e in manifest['episodes']), 'dataset_sha256':manifest['dataset_sha256']}
