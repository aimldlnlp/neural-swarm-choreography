"""Physical metrics calculated from saved rollouts, preserving failures."""
import json
from pathlib import Path

import numpy as np
from hive.recording import open_recording

from hive.dataset import sha256


def formation_metrics(positions: np.ndarray, targets: np.ndarray):
    positions=np.asarray(positions,dtype=float);targets=np.asarray(targets,dtype=float)
    if positions.shape!=targets.shape or positions.ndim!=3 or positions.shape[2]!=2 or not np.isfinite(positions).all() or not np.isfinite(targets).all() or positions.shape[1]==0:
        raise ValueError('expected finite matching [T,N,2] positions and targets')
    distances=np.linalg.norm(positions-targets,axis=2)
    return np.sqrt(np.mean(distances**2,axis=1)),np.mean(distances<=.2,axis=1)


def first_hold(times,eligible,start_s: float=0.,duration_s: float=2.) -> float | None:
    times=np.asarray(times,dtype=float);eligible=np.asarray(eligible,dtype=bool)
    if times.ndim!=1 or eligible.shape!=times.shape or len(times)<2 or np.any(np.diff(times)<=0):
        raise ValueError('invalid times or hold samples')
    start=None
    for t,good in zip(times,eligible):
        if t < start_s-1e-9: continue
        if good:
            if start is None:start=float(t)
            if t-start>=duration_s-1e-9:return start
        else:start=None
    return None


def time_rmse(times,error,start_s,end_s):
    times=np.asarray(times,dtype=float);error=np.asarray(error,dtype=float)
    if len(times)<2 or error.shape!=times.shape or np.any(np.diff(times)<=0) or not np.isfinite(error).all():
        raise ValueError('invalid RMSE samples')
    dt=np.diff(times)
    mask=(times[:-1]>=start_s-1e-9)&(times[:-1]<end_s-1e-9)
    if not np.any(mask) or times[0]>start_s+1e-9 or times[-1]<end_s-1e-9:
        raise ValueError('requested RMSE window is incomplete')
    return float(np.sqrt(np.average(error[:-1][mask]**2,weights=dt[mask])))


def summarize_rollout(run: Path) -> dict:
    run=Path(run); m=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    base={'controller':m['controller'],'seed':m['seed'],'family':m['family'],'dynamic':m['dynamic'],'status':m['status'],
          'run':str(run),'model_sha256':m.get('model_sha256'),'dataset_sha256':m.get('dataset_sha256')}
    if m['status']!='completed':
        return {**base,'failure':m.get('error','unknown'),'success':False}
    if sha256(run/'rollout.npz')!=m['rollout_sha256']:
        raise ValueError('rollout fingerprint mismatch')
    contacts=json.loads((run/'contacts.json').read_text(encoding='utf-8'))
    if len(contacts)!=m['contact_count']:raise ValueError('contact count mismatch')
    cfg=m['world_config'];dt=cfg['control_timestep_s'];physics_dt=cfg['physics_timestep_s'];n=cfg['agent_count'];duration=m['duration_s']
    with open_recording(run/'rollout.npz',n) as z:
        times=z['time_s'];error,achievement=formation_metrics(z['positions'],z['targets'])
        if len(times)!=round(duration/dt)+1 or not np.allclose(np.diff(times),dt,atol=1e-9,rtol=1e-8):
            raise ValueError('incomplete or irregular rollout timestamps')
        compact=m.get('recording_mode')=='compact'
        physical_keys=('velocities','substep_absolute_power') if compact else ('velocities','forces','physics_velocities')
        if any(not np.isfinite(z[k]).all() for k in physical_keys):
            raise ValueError('non-finite physical metric inputs')
        hold=(error<=.15)&(achievement>=.95)
        completion=first_hold(times,hold)
        velocity=z['velocities'];acc=np.diff(velocity,axis=0)/dt;jerk=np.diff(acc,axis=0)/dt
        speed=np.linalg.norm(velocity,axis=2)
        if compact:
            work=float(np.sum(z['substep_absolute_power'])*physics_dt)
        else:
            force=z['forces'];v_sub=z['physics_velocities']
            work=float(np.sum(np.abs(np.sum(force.astype(np.float64)*v_sub.astype(np.float64),axis=-1)))*physics_dt)
        clearance=z['clearance_m']
        pair=clearance[:,:,0];wall=clearance[:,:,1]
        control_ms=z['control_ns'].astype(float)/1e6
        result={**base,'agents':n,'duration_s':duration,'success':completion is not None if not m['dynamic'] else None,
                'completion_time_s':completion if not m['dynamic'] else None,'censored_at_s':duration if not m['dynamic'] and completion is None else None,
                'full_rmse_m':time_rmse(times,error,0,duration),'steady_rmse_m':time_rmse(times,error,max(0,duration-5),duration),
                'final_achievement':float(achievement[-1]),'mean_achievement':float(np.mean(achievement[:-1])),
                'contact_count':len(contacts),'contact_rate_per_agent_min':len(contacts)/(n*duration/60),'collision_free':len(contacts)==0,
                'agent_contact_count':sum(all(s.startswith('agent_') for s in x['pair']) for x in contacts),
                'wall_contact_count':sum(any(s.startswith('wall_') for s in x['pair']) for x in contacts),
                'min_agent_clearance_m':float(np.nanmin(pair)) if n>1 else None,'p05_agent_clearance_m':float(np.nanpercentile(pair,5)) if n>1 else None,
                'min_wall_clearance_m':float(np.min(wall)),'mean_speed_m_s':float(speed.mean()),'p95_speed_m_s':float(np.quantile(speed,.95)),
                'max_speed_m_s':float(speed.max()),'overspeed_fraction':float(np.mean(speed>cfg['max_speed_m_per_s'])),
                'rms_jerk_m_s3':float(np.sqrt(np.mean(np.sum(jerk**2,axis=2)))) if len(jerk) else None,
                'mechanical_work_j':work,'work_j_per_agent_s':work/(n*duration),
                'obs_policy_p95_ms':float(np.quantile(control_ms,.95)),'obs_policy_p50_ms':float(np.quantile(control_ms,.50)),
                'simulation_in_memory_rtf':duration/m['wall_seconds'],
                'headless_rtf':duration/m['wall_seconds_with_serialization'] if m.get('wall_seconds_with_serialization') else None,
                'wall_seconds':m.get('wall_seconds_with_serialization'),'simulation_in_memory_seconds':m['wall_seconds']}
        if m['dynamic']:
            from hive.development import DynamicCriteria,tracking_metrics
            rmse,fraction,success=tracking_metrics(times,error,achievement,dt,DynamicCriteria())
            result.update({'tracking_rmse_m':rmse,'tracking_achievement_fraction':fraction,'success':success,
                           'acquisition_rmse_m':time_rmse(times,error,0,10),
                           'segment_rmse_m': {f'{start}-{start+10}': time_rmse(times,error,start,start+10) for start in range(0,60,10)}})
        event=m.get('disturbance')
        if event:
            onset=event['start_tick']*dt;end=event['end_tick']*dt
            pre=(times>=onset-2-1e-9)&(times<onset-1e-9)
            eligible=bool(pre.any() and np.all(hold[pre]))
            recovered=first_hold(times,hold,start_s=end) if eligible else None
            post_contacts=sum(x['time_s']>=onset-1e-9 for x in contacts)
            result.update({'recovery_eligible':eligible,'recovery_success':recovered is not None if eligible else None,
                           'recovery_time_s':float(recovered-end) if recovered is not None else None,
                           'recovery_censored_at_s':float(duration-end) if eligible and recovered is None else None,
                           'post_event_peak_rmse_m':float(np.max(error[times>=onset-1e-9])),
                           'post_event_contact_count':post_contacts,
                           'post_event_contact_rate_per_agent_min':post_contacts/(n*(duration-onset)/60)})
        return result
