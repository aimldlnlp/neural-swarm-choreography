"""Record real closed-loop MuJoCo states and substep physical measurements."""
from dataclasses import asdict,replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid

import mujoco
import numpy as np

from hive.config import load_world_config
from hive.controllers import load_controller_config,local_expert,target_seeking
from hive.dataset import sha256,verify_frozen
from hive.observations import ObservationBuilder
from hive.reference import make_plan
from hive.recording import open_recording
from hive.resources import check_limits
from hive.simulation.world import World


def record_rollout(mission: Path, controller: str, seed: int, model_dir: Path | None,
                   family: str='ring', dynamic: bool=False, seconds: float=30., disturbance: dict | None=None,
                   agent_count: int | None=None, arena_size_m: float | None=None, mode: str='full',
                   retain_failure: bool=True) -> Path:
    mission=Path(mission);check_limits(mission)
    if mode not in ('full','compact'): raise ValueError('recording mode must be full or compact')
    world_config,control,teacher_hash=verify_frozen(Path.cwd())
    if agent_count is not None or arena_size_m is not None:
        world_config=replace(world_config,agent_count=agent_count if agent_count is not None else world_config.agent_count,
                             arena_size_m=arena_size_m if arena_size_m is not None else world_config.arena_size_m)
    if controller not in ('b0','b1','m1','m2'):
        raise ValueError('unsupported controller')
    if not np.isfinite(seconds) or seconds<=0 or not np.isclose(round(seconds/world_config.control_timestep_s)*world_config.control_timestep_s,seconds):
        raise ValueError('duration must be positive and aligned to control ticks')
    if dynamic and seconds!=60:
        raise ValueError('nominal dynamic schedule requires 60 seconds')
    student=None
    if controller in ('m1','m2'):
        if model_dir is None: raise ValueError('student controller requires a checkpoint')
        from hive.policy import Student
        import torch
        torch.set_num_threads(1)
        student=Student(model_dir,world_config.max_speed_m_per_s)
        if student.inputs != (6 if controller=='m1' else 26):
            raise ValueError('student checkpoint input size does not match controller')
    elif model_dir is not None:
        raise ValueError('classical controller must not receive a neural checkpoint')
    run=mission/('rollout-'+uuid.uuid4().hex);run.mkdir()
    manifest={'schema_version':1,'status':'running','controller':controller,'seed':seed,'family':family,'dynamic':dynamic,'duration_s':seconds,
              'created_utc':datetime.now(timezone.utc).isoformat(),'command':sys.argv,'world_config':asdict(world_config),'teacher_config':asdict(control),
              'teacher_sha256':teacher_hash,'versions':{'python':platform.python_version(),'numpy':np.__version__,'mujoco':mujoco.__version__},
              'model':str(model_dir) if model_dir else None,'model_sha256':student.metadata['checkpoint_sha256'] if student else None,
              'dataset_sha256':student.metadata['dataset_sha256'] if student else None,'disturbance':disturbance,
              'force_sampling':'MuJoCo actuator_force and post-step velocity each physics substep, stored float32',
              'time_alignment':'states/targets at control boundaries; commands applied over following interval',
              'recording_mode':mode, 'recording_schema':2,
              'compact_limitations':'Per-agent forces, substep velocities, commands and neighbor IDs are not retained; substep absolute power and maxima are retained.' if mode=='compact' else None}
    def save():
        temporary=run/'manifest.json.tmp'
        temporary.write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(temporary,run/'manifest.json')
    save()
    history={k:[] for k in ('time_s','qpos','qvel','positions','velocities','targets','target_velocities','neighbor_ids',
                             'commands_raw','commands_clipped','forces','physics_velocities','clearance_m','control_ns')}
    if mode=='compact':
        history.update({'substep_absolute_power':[], 'max_force':[], 'max_clipped_speed':[]})
    contacts=[]
    start=None
    try:
        world=World(world_config);initial=world.reset(seed)
        plan=make_plan(world_config,initial.positions,family,dynamic)
        builder=ObservationBuilder(world_config.sensing_radius_m,world_config.neighbor_count)
        manifest['initial_assignment']=plan.initial_assignment.tolist()
        manifest['transition_assignments']=[a.tolist() for a in plan.transition_assignments]
        (run/'model.xml').write_text(world.xml,encoding='utf-8')
        ticks=round(seconds/world_config.control_timestep_s); physics_per_control=world.substeps
        world.substeps=1
        start=time.perf_counter()
        for tick in range(ticks+1):
            if tick%100==0:check_limits(mission)
            state=world.state();target,reference_velocity=plan.reference(tick*world_config.control_timestep_s)
            history['time_s'].append(state.time);history['qpos'].append(world.data.qpos.copy());history['qvel'].append(world.data.qvel.copy())
            history['positions'].append(state.positions);history['velocities'].append(state.velocities)
            if not (np.array_equal(world.data.qpos.reshape(-1,2),state.positions) and np.array_equal(world.data.qvel.reshape(-1,2),state.velocities)):
                raise ValueError('state reconstruction is not exact')
            history['targets'].append(target);history['target_velocities'].append(reference_velocity)
            if tick==ticks: break
            begin=time.perf_counter_ns()
            observation=builder.build(state,target,reference_velocity)
            if student is not None: raw=student.predict_raw(observation.features)
            elif controller=='b0': raw=target_seeking(observation.features,control)
            else: raw=local_expert(observation.features,control)
            history['control_ns'].append(time.perf_counter_ns()-begin)
            history['neighbor_ids'].append(observation.neighbor_ids)
            history['commands_raw'].append(raw.copy())
            forces=[];physics_vel=[];clearances=[]
            external=None
            if disturbance and disturbance['start_tick'] <= tick < disturbance['end_tick']:
                external=np.asarray(disturbance['forces_n'],dtype=float)
            for _ in range(physics_per_control):
                step=world.step_control(raw,external)
                forces.append(world.data.actuator_force[world.actuator_ids].copy())
                physical=world.state()
                physics_vel.append(physical.velocities)
                pos=physical.positions
                pair=np.linalg.norm(pos[:,None,:]-pos[None,:,:],axis=2)-2*world_config.agent_radius_m
                np.fill_diagonal(pair,np.inf)
                wall=world_config.arena_size_m/2-world_config.agent_radius_m-np.abs(pos)
                clearances.append([float(np.min(pair)) if len(pos)>1 else np.nan,float(np.min(wall))])
                contacts.extend({'time_s':t,'pair':pair} for t,pair in step.contact_onsets)
            force_array=np.asarray(forces,dtype=np.float32);velocity_array=np.asarray(physics_vel,dtype=np.float32)
            history['commands_clipped'].append(step.clipped_commands)
            history['forces'].append(force_array);history['physics_velocities'].append(velocity_array)
            if mode=='compact':
                if not np.isfinite(force_array).all() or not np.isfinite(velocity_array).all(): raise RuntimeError('non-finite physical metric inputs')
                power=np.abs(np.sum(force_array.astype(np.float64)*velocity_array.astype(np.float64),axis=-1))
                history['substep_absolute_power'].append(np.sum(power,axis=1))
                history['max_force'].append(float(np.max(np.linalg.norm(force_array,axis=2))))
                history['max_clipped_speed'].append(float(np.max(np.linalg.norm(step.clipped_commands,axis=1))))
            history['clearance_m'].append(np.asarray(clearances))
            if not np.isfinite(step.state.positions).all() or not np.isfinite(step.state.velocities).all():
                raise RuntimeError('non-finite simulation state')
        manifest['warnings']=[int(w.number) for w in world.data.warning]
        if any(manifest['warnings']): raise RuntimeError('MuJoCo emitted simulation warnings')
        manifest['wall_seconds']=time.perf_counter()-start
        manifest['status']='completed'
        if mode=='compact':
            from hive.metrics import first_hold, formation_metrics
            times=np.asarray(history['time_s']); error,achievement=formation_metrics(history['positions'],history['targets'])
            hold=(error<=.15)&(achievement>=.95)
            if dynamic:
                from hive.development import DynamicCriteria,tracking_metrics
                _,_,success=tracking_metrics(times,error,achievement,world_config.control_timestep_s,DynamicCriteria())
            else:
                success=first_hold(times,hold) is not None
            if disturbance:
                onset=disturbance['start_tick']*world_config.control_timestep_s
                end=disturbance['end_tick']*world_config.control_timestep_s
                pre=(times>=onset-2-1e-9)&(times<onset-1e-9)
                eligible=bool(pre.any() and np.all(hold[pre]))
                success=success and eligible and first_hold(times,hold,start_s=end) is not None
            if retain_failure and not success:
                manifest.update({'recording_mode':'full','recording_schema':2,'diagnostic_reason':'task or recovery failure', 'compact_limitations':None})
    except BaseException as exc:
        manifest['status']='failed' if isinstance(exc,Exception) else 'interrupted'
        manifest['error']=f'{type(exc).__name__}: {exc}'
        if isinstance(exc,Exception):raise RuntimeError(f'rollout failed at {run}: {exc}') from exc
        raise
    finally:
        if history['time_s']:
            if manifest['status']!='completed':manifest['recording_schema']=1
            if mode=='compact' and manifest['status']!='completed':
                manifest.update({'recording_mode':'full','recording_schema':1,'diagnostic_reason':'interrupted or execution failure','compact_limitations':None})
            omitted={'positions','velocities'} if manifest['status']=='completed' else set()
            if manifest['recording_mode']=='compact':
                omitted.update({'neighbor_ids','commands_raw','commands_clipped','forces','physics_velocities'})
            np.savez_compressed(run/'rollout.npz',**{name:np.asarray(value) for name,value in history.items() if name not in omitted})
            manifest['rollout_sha256']=sha256(run/'rollout.npz')
        (run/'contacts.json').write_text(json.dumps(contacts,indent=2),encoding='utf-8')
        manifest['contact_count']=len(contacts)
        if start is not None:
            manifest['wall_seconds_with_serialization']=time.perf_counter()-start
            manifest['timing_scope']='excludes initialization; includes control, physics, in-memory recording and final rollout/contact serialization'
        save()
    return run


def validate_rollout(run: Path) -> dict:
    run=Path(run)
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='completed' or sha256(run/'rollout.npz')!=manifest['rollout_sha256']:
        raise ValueError('rollout incomplete or fingerprint mismatch')
    if any(manifest.get('warnings',[])):
        raise ValueError('MuJoCo warnings detected')
    cfg=manifest['world_config']; n=cfg['agent_count']; steps=round(manifest['duration_s']/cfg['control_timestep_s'])
    model=mujoco.MjModel.from_xml_path(str(run/'model.xml'));data=mujoco.MjData(model)
    ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'agent_{i}') for i in range(n)])
    if np.any(ids<0): raise ValueError('replay agent body mapping missing')
    with open_recording(run/'rollout.npz',n) as z:
        compact=manifest.get('recording_mode')=='compact'
        if z['positions'].shape!=(steps+1,n,2) or z['targets'].shape!=(steps+1,n,2) or (not compact and z['commands_raw'].shape!=(steps,n,2)):
            raise ValueError('rollout shape mismatch')
        if not compact and z['forces'].shape!=(steps,round(cfg['control_timestep_s']/cfg['physics_timestep_s']),n,2):
            raise ValueError('force sample shape mismatch')
        if compact and z['substep_absolute_power'].shape!=(steps,round(cfg['control_timestep_s']/cfg['physics_timestep_s'])):
            raise ValueError('power sample shape mismatch')
        if not all(np.isfinite(z[k]).all() for k in z.files if k!='clearance_m'):
            raise ValueError('non-finite rollout data')
        if not np.allclose(np.diff(z['time_s']),cfg['control_timestep_s'],atol=1e-9,rtol=1e-8):
            raise ValueError('rollout timestamps not uniform')
        speed_max=z['max_clipped_speed'] if compact else np.linalg.norm(z['commands_clipped'],axis=2)
        force_max=z['max_force'] if compact else np.linalg.norm(z['forces'],axis=3)
        if np.any(speed_max>cfg['max_speed_m_per_s']+1e-6) or np.any(force_max>cfg['max_force_n']+1e-6):
            raise ValueError('control or physical force limits violated')
        for index in np.unique(np.linspace(0,steps,7,dtype=int)):
            data.qpos[:]=z['qpos'][index];data.qvel[:]=z['qvel'][index];mujoco.mj_forward(model,data)
            if not np.allclose(data.xpos[ids,:2],z['positions'][index],atol=1e-9):
                raise ValueError('replayed state does not match recorded position')
        if not compact and manifest['controller'] in ('m1','m2'):
            from hive.policy import Student
            from hive.simulation.world import WorldState
            student=Student(Path(manifest['model']),cfg['max_speed_m_per_s'],manifest['dataset_sha256'])
            builder=ObservationBuilder(cfg['sensing_radius_m'],cfg['neighbor_count'])
            for index in np.unique(np.linspace(0,steps-1,min(20,steps),dtype=int)):
                state=WorldState(float(z['time_s'][index]),z['positions'][index],z['velocities'][index],np.arange(n,dtype=np.int32))
                observations=builder.build(state,z['targets'][index],z['target_velocities'][index])
                if not np.array_equal(observations.neighbor_ids,z['neighbor_ids'][index]):
                    raise ValueError('recorded neighbor topology mismatch')
                if not np.allclose(student.predict_raw(observations.features),z['commands_raw'][index],atol=1e-6,rtol=1e-6):
                    raise ValueError('recorded neural command does not match checkpoint')
        error=np.linalg.norm(z['positions']-z['targets'],axis=2)
        rmse=np.sqrt(np.mean(error**2,axis=1))
        return {'status':'passed','controller':manifest['controller'],'seed':manifest['seed'],'samples':len(rmse),
                'full_rmse_m':float(np.sqrt(np.mean(rmse[:-1]**2))),'final_rmse_m':float(rmse[-1]),'contacts':manifest['contact_count']}
