"""Frozen paired P0 evaluation; results are resumable and failures retained."""
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import platform
import sys
import tomllib
import uuid

import numpy as np

from hive.dataset import load_spec,sha256,verify_frozen
from hive.metrics import summarize_rollout
from hive.resources import check_limits
from hive.rollout import record_rollout


def failure_status(exc: Exception) -> str:
    """Only classify explicit target geometry violations as infeasible."""
    message = str(exc)
    geometry_errors = ('target wall clearance violated', 'target spacing violated',
                       'transition target paths violate spacing', 'rotation wall clearance violated',
                       'reference speed limit violated')
    return 'infeasible' if any(error in message for error in geometry_errors) else 'failed'


def load_protocol(path: Path, dataset_spec: Path) -> dict:
    with Path(path).open('rb') as file: cfg=tomllib.load(file)
    if cfg.get('schema_version')!=1 or cfg.get('environment_seeds')!=load_spec(dataset_spec)['evaluation_seeds']:
        raise ValueError('evaluation seeds do not match the isolated dataset registry')
    if cfg.get('model_seeds')!=[101,102,103] or len(set(cfg['environment_seeds']))!=20:
        raise ValueError('invalid required evaluation seeds')
    if (cfg['dynamic_tracking_start_s'],cfg['dynamic_tracking_end_s'],cfg['dynamic_rmse_limit_m'],cfg['dynamic_required_agent_fraction'],cfg['dynamic_required_time_fraction'])!=(10.,60.,.25,.95,.95):
        raise ValueError('evaluation criteria do not match approved ADR-014 protocol')
    return cfg


def conditions(cfg: dict,stage: str) -> list[dict]:
    if stage=='nominal':
        return ([{'name':'static-'+family,'family':family,'dynamic':False,'seconds':30.} for family in cfg['static_families']]
                + [{'name':'dynamic-ring','family':'ring','dynamic':True,'seconds':60.}])
    if stage=='robustness':
        result=[{'name':f'disturbance-{i}','family':'ring','dynamic':False,'seconds':30.,'disturbance_index':i} for i in range(4)]
        for family in cfg['unseen_families']:
            result.append({'name':'unseen-static-'+family,'family':family,'dynamic':False,'seconds':30.})
            result.append({'name':'unseen-dynamic-'+family,'family':family,'dynamic':True,'seconds':60.})
        for n in cfg['scaling_populations']:
            for regime in ('fixed-area','constant-density'):
                result.append({'name':f'scaling-{regime}-{n}','family':'grid','dynamic':False,'seconds':30.,'agents':n,
                               'arena_size_m':10. if regime=='fixed-area' else float(10.*np.sqrt(n/16))})
        return result
    raise ValueError('unknown evaluation stage')


def disturbance_event(config,seed: int,index: int,cfg: dict):
    fraction=cfg['disturbance_fractions'][index];delta_v=cfg['disturbance_nominal_delta_v_m_s'][index]
    if fraction==0:return None
    n=config.agent_count;count=max(1,int(np.floor(n*fraction+.5)))
    rng=np.random.default_rng(seed+710000+index*100000)
    ids=rng.choice(n,size=count,replace=False);angle=rng.uniform(0,2*np.pi,count)
    forces=np.zeros((n,2),dtype=float)
    forces[ids]=config.agent_mass_kg*delta_v/cfg['disturbance_duration_s']*np.column_stack((np.cos(angle),np.sin(angle)))
    start=round(cfg['disturbance_start_s']/config.control_timestep_s)
    ticks=round(cfg['disturbance_duration_s']/config.control_timestep_s)
    if not np.isclose(ticks*config.control_timestep_s,cfg['disturbance_duration_s']):raise ValueError('disturbance duration is not tick-aligned')
    return {'start_tick':start,'end_tick':start+ticks,'forces_n':forces.tolist(),'agent_ids':ids.tolist(),
            'nominal_delta_v_m_s':delta_v,'duration_s':cfg['disturbance_duration_s'],'rounding':'nearest integer, half up'}


def nominal_grid_reuse(mission: Path, signature: dict, world_config: dict) -> tuple[dict, str]:
    """Use audited nominal grid rollouts only for identical 16-agent scaling conditions."""
    candidates=list(mission.glob('evaluation-nominal-full-*'))
    if len(candidates)!=1: raise ValueError('exactly one nominal full evaluation is required for scaling reuse')
    nominal=candidates[0]
    manifest=json.loads((nominal/'manifest.json').read_text(encoding='utf-8'))
    audit_path=mission/'audit-nominal-20261207'/'summary.json'
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    old=manifest['signature']
    for key in ('effective_seeds','protocol_sha256','dataset_sha256','teacher_sha256','checkpoint_sha256'):
        if old[key]!=signature[key]: raise ValueError(f'nominal reuse provenance mismatch: {key}')
    if manifest['status']!='completed' or manifest['world_config']!=world_config:
        raise ValueError('nominal reuse world or status mismatch')
    if (audit['status']!='passed' or audit['source_manifest_sha256']!=sha256(nominal/'manifest.json') or
            audit['source_episode_metrics_sha256']!=sha256(nominal/'episode_metrics.jsonl')):
        raise ValueError('nominal evaluation audit missing or changed')
    records={}
    for line in (nominal/'episode_metrics.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row['condition']!='static-grid':continue
        if row['scenario']!={'name':'static-grid','family':'grid','dynamic':False,'seconds':30.}:
            raise ValueError('nominal grid scenario mismatch')
        key=(row['seed'],row['controller'],row['model_seed'])
        if key in records:raise ValueError('duplicate nominal grid record')
        records[key]=row
    methods=[('b0',None),('b1',None)]+[(name.split('-')[0],int(name.split('-')[1])) for name in signature['checkpoint_sha256']]
    expected={(seed,controller,model_seed) for seed in signature['effective_seeds'] for controller,model_seed in methods}
    if set(records)!=expected or any(row['status']!='completed' for row in records.values()):
        raise ValueError('nominal grid source coverage is incomplete')
    return records,sha256(nominal/'episode_metrics.jsonl')


def evaluate(mission: Path, training: Path, stage: str, profile: str='full', resume: Path | None=None) -> Path:
    mission,training=Path(mission),Path(training);check_limits(mission)
    world,_,teacher_hash=verify_frozen(Path.cwd())
    cfg=load_protocol(Path('configs/evaluation.toml'),Path('configs/dataset.toml'))
    config_hash=sha256(Path('configs/evaluation.toml'))
    training_manifest=json.loads((training/'manifest.json').read_text(encoding='utf-8'))
    if training_manifest['status']!='completed' or training_manifest['profile']!='full':raise ValueError('full training is not complete')
    dataset=Path(training_manifest['dataset']);data_manifest=json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
    if data_manifest['dataset_sha256']!=training_manifest['dataset_sha256'] or data_manifest['teacher_sha256']!=teacher_hash:
        raise ValueError('training, dataset and frozen teacher provenance differ')
    if profile not in ('smoke','full'):raise ValueError('evaluation profile must be smoke or full')
    effective_seeds=cfg['environment_seeds'] if profile=='full' else load_spec(Path('configs/dataset.toml'))['development_seeds'][:1]
    effective_conditions=conditions(cfg,stage)
    if profile=='smoke' and stage=='robustness':
        effective_conditions=[c for c in effective_conditions if c['name'] in ('disturbance-2','scaling-fixed-area-32','unseen-static-flower','unseen-dynamic-flower')]
    methods=[('b0',None,None),('b1',None,None)]
    for controller,inputs in (('m1',6),('m2',26)):
        for seed in cfg['model_seeds'] if profile=='full' else cfg['model_seeds'][:1]:
            path=training/f'{inputs}-input-seed-{seed}'
            meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
            if meta['dataset_sha256']!=training_manifest['dataset_sha256'] or sha256(path/'best.pt')!=meta['checkpoint_sha256']:
                raise ValueError('checkpoint provenance mismatch')
            methods.append((controller,seed,path))
    run=Path(resume) if resume else mission/('evaluation-'+stage+'-'+profile+'-'+uuid.uuid4().hex)
    signature={'stage':stage,'profile':profile,'effective_seeds':effective_seeds,'protocol_sha256':config_hash,'dataset_sha256':training_manifest['dataset_sha256'],
               'teacher_sha256':teacher_hash,'checkpoint_sha256':{f'{m}-{s}':sha256(p/'best.pt') for m,s,p in methods if p is not None}}
    if resume:
        manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        if manifest['signature']!=signature:raise ValueError('evaluation resume provenance mismatch')
        original={c['name']:c for c in manifest['conditions']}
        current={c['name']:c for c in effective_conditions}
        if len(original)!=len(manifest['conditions']) or len(current)!=len(effective_conditions) or original!=current:
            raise ValueError('evaluation resume conditions mismatch')
    else:
        run.mkdir();manifest={'schema_version':1,'status':'running','kind':'P0 final paired evaluation' if profile=='full' else 'development smoke; not final evaluation','signature':signature,
                              'created_utc':datetime.now(timezone.utc).isoformat(),'command':sys.argv,'protocol':cfg,
                              'conditions':effective_conditions,'world_config':training_manifest.get('world_config',data_manifest['world_config']),
                              'training_manifest_sha256':sha256(training/'manifest.json'),'python':platform.python_version(),
                              'failure_policy':'failed and infeasible episodes retained; never discarded'}
    reuse, reuse_hash = ({}, None)
    if stage=='robustness' and profile=='full':
        from dataclasses import asdict
        reuse,reuse_hash=nominal_grid_reuse(mission,signature,asdict(world))
    def save():
        temporary=run/'manifest.json.tmp'
        temporary.write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(temporary,run/'manifest.json')
    path=run/'episode_metrics.jsonl'
    completed={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line:
                row=json.loads(line);key=(row['condition'],row['seed'],row['controller'],row['model_seed'])
                if key in completed:raise ValueError('duplicate completed evaluation entry')
                completed[key]=row
    manifest['status']='running'
    manifest['episodes_recorded']=len(completed)
    manifest.pop('error', None)
    save()
    total=len(effective_conditions)*len(effective_seeds)*len(methods)
    full_failures=set()
    for row in completed.values():
        failed=(row.get('success') is False or row.get('recovery_success') is False or row.get('recovery_eligible') is False)
        if failed and row.get('run'):
            prior=json.loads((Path(row['run'])/'manifest.json').read_text(encoding='utf-8'))
            if prior.get('recording_mode','full')=='full':
                full_failures.add((row['condition'],row['controller'],row['model_seed']))
    try:
        with path.open('a',encoding='utf-8') as file:
            for condition in effective_conditions:
                for seed in effective_seeds:
                    event=disturbance_event(world,seed,condition['disturbance_index'],cfg) if 'disturbance_index' in condition else None
                    for controller,model_seed,model_path in methods:
                        key=(condition['name'],seed,controller,model_seed)
                        if key in completed:continue
                        check_limits(mission)
                        try:
                            if condition['name'] in ('scaling-fixed-area-16','scaling-constant-density-16'):
                                if (condition['family'],condition['dynamic'],condition['seconds'],condition['agents'],condition['arena_size_m']) != ('grid',False,30.,16,10.):
                                    raise ValueError('scaling condition is not identical to nominal grid')
                                source=reuse.get((seed,controller,model_seed))
                                if source is None or source['status']!='completed':raise ValueError('audited nominal grid source is unavailable')
                                rollout=Path(source['run'])
                                saved=json.loads((rollout/'manifest.json').read_text(encoding='utf-8'))
                                if sha256(rollout/'rollout.npz')!=saved['rollout_sha256']:raise ValueError('reused rollout hash mismatch')
                                if controller in ('m1','m2') and saved['model_sha256']!=signature['checkpoint_sha256'][f'{controller}-{model_seed}']:
                                    raise ValueError('reused rollout checkpoint mismatch')
                                row=dict(source);row['reused_nominal_episode_metrics_sha256']=reuse_hash
                            else:
                                # Last seed is always full; preserve the first task/recovery failure per condition and method as full.
                                mode='full' if seed==effective_seeds[-1] else 'compact'
                                group=(condition['name'],controller,model_seed)
                                rollout=record_rollout(mission,controller,seed,model_path,condition['family'],condition['dynamic'],condition['seconds'],event,
                                                       condition.get('agents'),condition.get('arena_size_m'),mode=mode,retain_failure=group not in full_failures)
                                row=summarize_rollout(rollout)
                                if (row.get('success') is False or row.get('recovery_success') is False or row.get('recovery_eligible') is False):
                                    saved=json.loads((rollout/'manifest.json').read_text(encoding='utf-8'))
                                    if saved.get('recording_mode','full')=='full':full_failures.add(group)
                        except Exception as exc:
                            if ('mission 12-hour limit' in str(exc) or 'mission disk limit' in str(exc)
                                    or condition['name'] in ('scaling-fixed-area-16','scaling-constant-density-16')):raise
                            row={'status':failure_status(exc),'error':f'{type(exc).__name__}: {exc}','controller':controller,'seed':seed,'success':False}
                        row.update({'condition':condition['name'],'model_seed':model_seed,'scenario':condition})
                        file.write(json.dumps(row,allow_nan=False)+'\n');file.flush();completed[key]=row
                        if len(completed)%20==0:print(f'{stage}: {len(completed)}/{total} episodes recorded',flush=True)
        manifest['status']='completed';manifest['episodes_recorded']=len(completed)
        manifest['episode_failures']=sum(r['status']!='completed' for r in completed.values())
    except BaseException as exc:
        manifest['status']='interrupted';manifest['error']=f'{type(exc).__name__}: {exc}';manifest['episodes_recorded']=len(completed)
        raise
    finally:save()
    return run


def export_results(run: Path, partial_output: Path | None = None) -> dict:
    run=Path(run)
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='completed' and partial_output is None:raise ValueError('evaluation is incomplete')
    if partial_output is not None and manifest['status'] not in ('completed','interrupted'):
        raise ValueError('cannot export a running or unknown evaluation')
    output=Path(partial_output) if partial_output is not None else run
    rows=[json.loads(line) for line in (run/'episode_metrics.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if manifest.get('episodes_recorded') is not None and len(rows)!=manifest['episodes_recorded']:raise ValueError('evaluation count mismatch')
    keys=[(x['condition'],x['seed'],x['controller'],x['model_seed']) for x in rows]
    if len(keys)!=len(set(keys)):raise ValueError('duplicate evaluation records')
    if partial_output is not None:output.mkdir(parents=True,exist_ok=False)
    groups={}
    for row in rows:groups.setdefault((row['condition'],row['controller'],row['model_seed']),[]).append(row)
    signature=manifest.get('signature',{})
    expected_seeds=signature.get('effective_seeds',[])
    expected_methods=[('b0',None),('b1',None)]+[(name.split('-')[0],int(name.split('-')[1])) for name in signature.get('checkpoint_sha256',{})]
    expected_groups={(c['name'],controller,model_seed) for c in manifest.get('conditions',[]) for controller,model_seed in expected_methods}
    if expected_seeds and (set(groups)-expected_groups or any(row['seed'] not in expected_seeds for row in rows)):
        raise ValueError('evaluation contains unexpected condition, method or seed')
    aggregate=[]
    for (condition,controller,model_seed),group in sorted(groups.items(),key=lambda item:str(item[0])):
        complete=[x for x in group if x['status']=='completed']
        metric='tracking_rmse_m' if group[0]['scenario']['dynamic'] else 'steady_rmse_m'
        values=np.array([x[metric] for x in complete if x.get(metric) is not None],dtype=float)
        count=len(group);eligible=sum(x['status']!='infeasible' for x in group)
        success=sum(x.get('success') is True and x['status']!='infeasible' for x in group)
        if eligible:
            p=success/eligible;z=1.959963984540054;den=1+z*z/eligible
            center=(p+z*z/(2*eligible))/den;half=z*np.sqrt(p*(1-p)/eligible+z*z/(4*eligible**2))/den
            low,high=max(0,center-half),min(1,center+half)
        else:
            p=low=high=None
        aggregate.append({'condition':condition,'controller':controller,'model_seed':model_seed,'episodes':count,
                          'expected_episodes':len(expected_seeds) if expected_seeds else None,
                          'missing_episodes':max(0,len(expected_seeds)-count) if expected_seeds else None,'completed':len(complete),
                          'failures':count-len(complete),'infeasible':sum(x['status']=='infeasible' for x in group),
                          'execution_failures':sum(x['status']=='failed' for x in group),
                          'eligible_episodes':eligible,'successes':success,'success_rate':p,'success_wilson_low':low,
                          'success_wilson_high':high,'metric':metric,'metric_count':len(values),
                          'mean_m':float(values.mean()) if len(values) else None,'median_m':float(np.median(values)) if len(values) else None,
                          'p95_m':float(np.quantile(values,.95)) if len(values) else None,
                          'std_m':float(values.std(ddof=1)) if len(values)>1 else None,
                          'contact_events':sum(x.get('contact_count',0) for x in complete),
                          'collision_free_episodes':sum(x.get('collision_free') is True for x in complete)})
    recovery=[]
    for (condition,controller,model_seed),group in sorted(groups.items(),key=lambda item:str(item[0])):
        if not condition.startswith('disturbance-') or condition=='disturbance-0':continue
        eligible=[x for x in group if x.get('recovery_eligible') is True]
        recovered=[x for x in eligible if x.get('recovery_success') is True]
        times=[x['recovery_time_s'] for x in recovered if x.get('recovery_time_s') is not None]
        recovery.append({'condition':condition,'controller':controller,'model_seed':model_seed,'episodes':len(group),
                         'eligible':len(eligible),'recovered':len(recovered),
                         'recovery_success_rate':len(recovered)/len(eligible) if eligible else None,
                         'precondition_failures':sum(x.get('recovery_eligible') is False for x in group),
                         'unavailable':sum(x.get('recovery_eligible') is None for x in group),
                         'censored':sum(x.get('recovery_eligible') is True and x.get('recovery_success') is False for x in group),
                         'median_recovery_s':float(np.median(times)) if times else None,
                         'post_event_contact_onsets':sum(x.get('post_event_contact_count',0) for x in group)})
    paired=[];rng=np.random.default_rng(90210)
    for (condition,controller,model_seed),group in sorted(groups.items(),key=lambda item:str(item[0])):
        if controller not in ('m1','m2'):continue
        reference={x['seed']:x for x in groups.get((condition,'b1',None),[]) if x['status']=='completed'}
        metric='tracking_rmse_m' if group[0]['scenario']['dynamic'] else 'steady_rmse_m'
        differences=np.array([x[metric]-reference[x['seed']][metric] for x in group if x['status']=='completed' and x['seed'] in reference and x.get(metric) is not None and reference[x['seed']].get(metric) is not None])
        if not len(differences):continue
        samples=np.mean(differences[rng.integers(0,len(differences),(1000,len(differences)))],axis=1)
        paired.append({'condition':condition,'controller':controller,'model_seed':model_seed,'metric':metric,'paired_environment_seeds':len(differences),
                       'mean_student_minus_classical_m':float(differences.mean()),'bootstrap_95_low_m':float(np.quantile(samples,.025)),
                       'bootstrap_95_high_m':float(np.quantile(samples,.975))})
    def write_csv(path,data):
        if not data:return
        with path.open('w',encoding='utf-8',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    write_csv(output/'aggregate_metrics.csv',aggregate);write_csv(output/'paired_differences.csv',paired)
    write_csv(output/'recovery_summary.csv',recovery)
    summary={'status':'partial' if manifest['status']!='completed' else 'completed','source_run':str(run),
             'source_manifest_sha256':sha256(run/'manifest.json'),'source_episodes_sha256':sha256(run/'episode_metrics.jsonl'),
             'episodes':len(rows),'failed':sum(x['status']!='completed' for x in rows),
             'planned_episode_keys':len(expected_groups)*len(expected_seeds) if expected_seeds else None,
             'missing_episode_keys':max(0,len(expected_groups)*len(expected_seeds)-len(rows)) if expected_seeds else None,
             'absent_groups':[list(group) for group in sorted(expected_groups-set(groups),key=str)],
             'aggregate_rows':len(aggregate),'paired_rows':len(paired),'recovery_rows':len(recovery),'bootstrap':'1000 paired-environment-seed resamples per model seed',
             'model_seed_warning':'three model seeds are not independent environment episodes',
             'partial_warning':'incomplete conditions and small groups must not be interpreted as a full evaluation' if manifest['status']!='completed' else None}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
