from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hive.config import load_world_config
from hive.policy import Student
from hive.reference import make_plan
from hive.simulation.world import World
from hive.training import Policy


ROOT=Path(__file__).resolve().parents[1]
CONFIG=load_world_config(ROOT/'configs/simulation.toml')


def test_recording_substeps_match_regular_physics():
    config=replace(CONFIG,agent_count=2)
    first,second=World(config),World(config)
    first.reset(52);second.reset(52)
    second.substeps=1
    command=np.array([[.7,.3],[-.3,.5]])
    ext=np.array([[1.,0.],[0.,0.]])
    for _ in range(100):
        a=first.step_control(command,ext)
        for _ in range(4):
            b=second.step_control(command,ext)
            np.testing.assert_allclose(second.data.actuator_force[second.actuator_ids], b.forces[-1],atol=1e-12)
        np.testing.assert_allclose(a.state.positions,b.state.positions,atol=1e-12)
        np.testing.assert_allclose(a.state.velocities,b.state.velocities,atol=1e-12)
        assert a.state.time==pytest.approx(b.state.time,abs=1e-12)


def test_plan_is_deterministic_and_returns_continuous_reference():
    state=World(CONFIG).reset(11)
    a,b=make_plan(CONFIG,state.positions,dynamic=True),make_plan(CONFIG,state.positions,dynamic=True)
    np.testing.assert_array_equal(a.initial_assignment,b.initial_assignment)
    for t in (0,10,20,30,40,50,52,60):
        p,v=a.reference(t);p2,v2=b.reference(t)
        np.testing.assert_allclose(p,p2);np.testing.assert_allclose(v,v2)
        assert np.isfinite(p).all() and np.isfinite(v).all()
    for t in (10,20,30,40,50,52):
        before=a.reference(t-1e-6)[0]; after=a.reference(t+1e-6)[0]
        np.testing.assert_allclose(before,after,atol=1e-6)


def test_student_safe_checkpoint_and_tamper_detection(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    model=Policy(26).eval()
    checkpoint=tmp_path/'best.pt';torch.save(model.state_dict(),checkpoint)
    meta={'status':'completed','inputs':26,'outputs':2,'activation':'SiLU','feature_schema':'v1',
          'target_speed_cap_m_per_s':1.5,'dataset_sha256':'abc',
          'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          'scaler_mean':[0.]*26,'scaler_std':[1.]*26}
    (tmp_path/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
    student=Student(tmp_path,1.5,'abc')
    x=np.zeros((4,26),dtype=np.float32)
    with torch.inference_mode(): expected=model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(student.predict_raw(x),expected,atol=1e-7)
    with pytest.raises(ValueError,match='dataset'):
        Student(tmp_path,1.5,'wrong')
    with checkpoint.open('ab') as file: file.write(b'bad')
    with pytest.raises(ValueError,match='fingerprint'):
        Student(tmp_path,1.5)
