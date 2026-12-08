from pathlib import Path
import csv
import json
import numpy as np
import pytest

from hive.config import load_world_config
from hive.evaluation import conditions,disturbance_event,export_results,load_protocol,failure_status


ROOT=Path(__file__).resolve().parents[1]


def test_geometry_failure_is_distinct_from_controller_and_spawn_failures():
    assert failure_status(RuntimeError('rollout failed: target spacing violated')) == 'infeasible'
    assert failure_status(RuntimeError('could not place agents with required spawn clearance')) == 'failed'
    assert failure_status(RuntimeError('non-finite simulation state')) == 'failed'


def test_protocol_partitions_and_paired_disturbance():
    cfg=load_protocol(ROOT/'configs/evaluation.toml',ROOT/'configs/dataset.toml')
    world=load_world_config(ROOT/'configs/simulation.toml')
    assert len(conditions(cfg,'nominal'))==5
    assert len(conditions(cfg,'robustness'))==18
    names=[c['name'] for c in conditions(cfg,'robustness')]
    assert names.index('scaling-constant-density-32') < names.index('scaling-fixed-area-64')
    assert disturbance_event(world,5000,0,cfg) is None
    a=disturbance_event(world,5000,2,cfg);b=disturbance_event(world,5000,2,cfg)
    assert a==b and len(a['agent_ids'])==4 and a['end_tick']-a['start_tick']==5
    impulses=np.linalg.norm(np.asarray(a['forces_n']),axis=1)*a['duration_s']
    np.testing.assert_allclose(impulses[a['agent_ids']],.5*world.agent_mass_kg)


def test_aggregate_preserves_failure_and_pairs_by_environment_seed(tmp_path):
    rows=[]
    for seed in (1,2):
        rows.append({'condition':'c','controller':'b1','model_seed':None,'seed':seed,'status':'completed','success':True,
                     'scenario':{'dynamic':False},'steady_rmse_m':.1*seed,'contact_count':0,'collision_free':True})
        rows.append({'condition':'c','controller':'m2','model_seed':101,'seed':seed,'status':'completed' if seed==1 else 'failed',
                     'success':seed==1,'scenario':{'dynamic':False},'steady_rmse_m':.15,'contact_count':0,'collision_free':True})
    (tmp_path/'manifest.json').write_text(json.dumps({'status':'completed','episodes_recorded':len(rows)}),encoding='utf-8')
    (tmp_path/'episode_metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf-8')
    summary=export_results(tmp_path)
    assert summary['failed']==1
    with (tmp_path/'aggregate_metrics.csv').open(newline='',encoding='utf-8') as f:out=list(csv.DictReader(f))
    m2=next(x for x in out if x['controller']=='m2')
    assert m2['episodes']=='2' and m2['completed']=='1' and m2['successes']=='1'
    with (tmp_path/'paired_differences.csv').open(newline='',encoding='utf-8') as f:paired=list(csv.DictReader(f))
    assert paired[0]['paired_environment_seeds']=='1'
    assert float(paired[0]['mean_student_minus_classical_m'])==pytest.approx(.05)


def test_infeasible_geometry_is_excluded_from_success_denominator(tmp_path):
    rows=[{'condition':'c','controller':'b1','model_seed':None,'seed':1,'status':'infeasible',
           'success':False,'scenario':{'dynamic':False}}]
    (tmp_path/'manifest.json').write_text(json.dumps({'status':'completed','episodes_recorded':1}),encoding='utf-8')
    (tmp_path/'episode_metrics.jsonl').write_text(json.dumps(rows[0])+'\n',encoding='utf-8')
    export_results(tmp_path)
    with (tmp_path/'aggregate_metrics.csv').open(newline='',encoding='utf-8') as f:out=list(csv.DictReader(f))
    assert out[0]['infeasible']=='1' and out[0]['eligible_episodes']=='0'
    assert out[0]['success_rate']=='' and out[0]['success_wilson_low']==''


def test_recovery_reports_precondition_and_censored_episodes(tmp_path):
    common={'condition':'disturbance-2','controller':'b1','model_seed':None,'status':'completed',
            'success':True,'scenario':{'dynamic':False},'steady_rmse_m':.1}
    rows=[{**common,'seed':1,'recovery_eligible':True,'recovery_success':True,'recovery_time_s':2.,'post_event_contact_count':1},
          {**common,'seed':2,'recovery_eligible':True,'recovery_success':False,'recovery_time_s':None},
          {**common,'seed':3,'recovery_eligible':False,'recovery_success':None}]
    (tmp_path/'manifest.json').write_text(json.dumps({'status':'completed','episodes_recorded':3}),encoding='utf-8')
    (tmp_path/'episode_metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf-8')
    export_results(tmp_path)
    with (tmp_path/'recovery_summary.csv').open(newline='',encoding='utf-8') as f:row=next(csv.DictReader(f))
    assert (row['eligible'],row['recovered'],row['censored'],row['precondition_failures'])==('2','1','1','1')
    assert float(row['recovery_success_rate'])==.5 and row['post_event_contact_onsets']=='1'


def test_interrupted_evaluation_export_is_explicitly_partial(tmp_path):
    run=tmp_path/'run';run.mkdir()
    row={'condition':'c','controller':'b1','model_seed':None,'seed':1,'status':'completed',
         'success':True,'scenario':{'dynamic':False},'steady_rmse_m':.1}
    (run/'manifest.json').write_text(json.dumps({'status':'interrupted','episodes_recorded':1}),encoding='utf-8')
    (run/'episode_metrics.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='incomplete'):export_results(run)
    result=export_results(run,tmp_path/'partial')
    assert result['status']=='partial' and result['partial_warning']
    assert not (run/'aggregate_metrics.csv').exists()


def test_resume_marks_manifest_running_with_reconciled_count(tmp_path, monkeypatch):
    import hive.evaluation as evaluation
    mission=tmp_path/'mission'; mission.mkdir()
    training=tmp_path/'training'; training.mkdir()
    dataset=tmp_path/'dataset'; dataset.mkdir()
    run=tmp_path/'run'; run.mkdir()
    (dataset/'manifest.json').write_text(json.dumps({'dataset_sha256':'data','teacher_sha256':'teacher','world_config':{}}))
    (training/'manifest.json').write_text(json.dumps({'status':'completed','profile':'full','dataset':str(dataset),'dataset_sha256':'data'}))
    for inputs in (6,26):
        model=training/f'{inputs}-input-seed-101'; model.mkdir()
        (model/'metadata.json').write_text(json.dumps({'dataset_sha256':'data','checkpoint_sha256':'hash'}))
    condition={'name':'static-ring','family':'ring','dynamic':False,'seconds':30.}
    signature={'stage':'nominal','profile':'smoke','effective_seeds':[4000], 'protocol_sha256':'hash',
               'dataset_sha256':'data','teacher_sha256':'teacher','checkpoint_sha256':{'m1-101':'hash','m2-101':'hash'}}
    (run/'manifest.json').write_text(json.dumps({'status':'interrupted','episodes_recorded':0,'error':'old','signature':signature,'conditions':[condition]}))
    row={'condition':'static-ring','seed':4000,'controller':'b0','model_seed':None,'status':'completed'}
    (run/'episode_metrics.jsonl').write_text(json.dumps(row)+'\n')
    monkeypatch.setattr(evaluation,'verify_frozen',lambda _: (None,None,'teacher'))
    monkeypatch.setattr(evaluation,'load_protocol',lambda *_: {'model_seeds':[101]})
    monkeypatch.setattr(evaluation,'load_spec',lambda _: {'development_seeds':[4000]})
    monkeypatch.setattr(evaluation,'conditions',lambda *_: [condition])
    monkeypatch.setattr(evaluation,'sha256',lambda _: 'hash')
    calls=0
    def check(_):
        nonlocal calls
        calls+=1
        if calls==2:
            current=json.loads((run/'manifest.json').read_text())
            assert current['status']=='running' and current['episodes_recorded']==1 and 'error' not in current
            raise RuntimeError('mission disk limit reached')
    monkeypatch.setattr(evaluation,'check_limits',check)
    with pytest.raises(RuntimeError,match='mission disk limit'):
        evaluation.evaluate(mission,training,'nominal','smoke',run)
    saved=json.loads((run/'manifest.json').read_text())
    assert saved['status']=='interrupted' and saved['episodes_recorded']==1
