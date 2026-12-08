"""CPU-only supervised imitation, train-only selection and resumable checkpoints."""
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import sys
import time
import tomllib
import uuid

import numpy as np
import torch
from torch import nn

from hive.dataset import normalize, sha256, validate_dataset, verify_frozen
from hive.resources import check_limits


class Policy(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        if inputs not in (6, 26):
            raise ValueError('unsupported feature schema')
        self.layers = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.layers(x)


def settings(path: Path) -> dict:
    with Path(path).open('rb') as file: cfg=tomllib.load(file)
    expected={'schema_version','seeds','max_epochs','patience','min_delta','batch_size','learning_rate','weight_decay','cpu_threads'}
    if set(cfg) != expected or cfg['schema_version'] != 1:
        raise ValueError('invalid training configuration schema')
    if not isinstance(cfg['seeds'],list) or len(cfg['seeds']) != 3 or len(set(cfg['seeds'])) != 3 or any(type(v) is not int or v<0 for v in cfg['seeds']):
        raise ValueError('training requires three distinct nonnegative seeds')
    for key in ('max_epochs','patience','batch_size','cpu_threads'):
        if type(cfg[key]) is not int or cfg[key] <= 0: raise ValueError(f'invalid {key}')
    if cfg['cpu_threads']>8: raise ValueError('CPU thread limit exceeded')
    for key in ('min_delta','learning_rate','weight_decay'):
        if type(cfg[key]) not in (int,float) or not np.isfinite(cfg[key]) or cfg[key]<0 or (key=='learning_rate' and cfg[key]==0):
            raise ValueError(f'invalid {key}')
    return cfg


def load_splits(dataset: Path):
    info = validate_dataset(dataset)
    manifest=json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
    _, _, teacher_hash = verify_frozen(Path.cwd())
    if manifest['teacher_sha256'] != teacher_hash:
        raise ValueError('dataset was not generated from the current frozen teacher')
    with np.load(dataset/'scaler.npz',allow_pickle=False) as scaler:
        mean,std=scaler['mean'].copy(),scaler['std'].copy()
    groups={name:[[],[]] for name in ('train','validation','test')}
    for episode in manifest['episodes']:
        if episode['status']!='completed': continue
        with np.load(dataset/episode['file'],allow_pickle=False) as data:
            groups[episode['split']][0].append(normalize(data['features'],mean,std))
            groups[episode['split']][1].append(data['labels'].copy())
    arrays={k:(np.concatenate(v[0]),np.concatenate(v[1])) for k,v in groups.items()}
    return arrays,mean,std,info,manifest['world_config']['max_speed_m_per_s']


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    diff=prediction.astype(np.float64)-target.astype(np.float64)
    mse=float(np.mean(diff**2)); mae=float(np.mean(np.abs(diff)))
    sse=np.sum(diff**2,axis=0); sst=np.sum((target-target.mean(axis=0))**2,axis=0)
    r2=[float(1-sse[i]/sst[i]) if sst[i]>1e-12 else None for i in range(2)]
    return {'mse_m2_per_s2':mse,'rmse_m_per_s':float(np.sqrt(mse)),'mae_m_per_s':mae,'r2_by_axis':r2,'count':len(target)}


def _atomic_torch_save(data, path: Path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)


def tiny_overfit() -> tuple[float,float]:
    torch.manual_seed(71)
    x=torch.randn(24,26,device='cpu')
    y=torch.stack((.5*x[:,0]-.2*x[:,1], .3*x[:,2]+.1*x[:,3]),dim=1)
    model=Policy(26).to('cpu'); opt=torch.optim.Adam(model.parameters(),lr=.01)
    initial=float(nn.functional.mse_loss(model(x),y).detach())
    for _ in range(300):
        opt.zero_grad(set_to_none=True); loss=nn.functional.mse_loss(model(x),y); loss.backward(); opt.step()
    final=float(nn.functional.mse_loss(model(x),y).detach())
    return initial,final


def train(mission: Path, dataset: Path, profile: str, resume: Path | None = None) -> Path:
    mission,dataset=Path(mission),Path(dataset)
    check_limits(mission)
    if torch.version.cuda is not None or getattr(torch.version,'hip',None) is not None:
        raise RuntimeError('CPU-only PyTorch build is required')
    cfg=settings(Path('configs/training.toml'))
    torch.set_num_threads(cfg['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    initial,final=tiny_overfit()
    if not final < initial*.01:
        raise RuntimeError(f'tiny overfit failed: {initial} -> {final}')
    arrays,mean,std,info,speed_cap=load_splits(dataset)
    if info['profile'] != profile:
        raise ValueError('training profile must match dataset profile')
    target_epochs=5 if profile=='smoke' else cfg['max_epochs']
    seeds=cfg['seeds'][:1] if profile=='smoke' else cfg['seeds']
    run=Path(resume) if resume else mission/('training-'+profile+'-'+uuid.uuid4().hex)
    if resume:
        manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        if manifest['dataset_sha256']!=info['dataset_sha256'] or manifest['config']!=cfg or manifest['profile']!=profile:
            raise ValueError('training resume configuration mismatch')
    else:
        run.mkdir()
        manifest={'schema_version':1,'status':'running','profile':profile,'dataset':str(dataset),'dataset_sha256':info['dataset_sha256'],
                  'config':cfg,'created_utc':datetime.now(timezone.utc).isoformat(),'command':sys.argv,
                  'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__},
                  'tiny_overfit':{'initial_mse':initial,'final_mse':final},'models':[]}
    def save_manifest(): (run/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    save_manifest()
    try:
        for inputs in (6,26):
            for seed in seeds:
                check_limits(mission)
                label=f'{inputs}-input-seed-{seed}'; path=run/label; path.mkdir(exist_ok=True)
                if (path/'metadata.json').exists():
                    existing=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
                    if existing.get('status')=='completed' and sha256(path/'best.pt')==existing.get('checkpoint_sha256'):
                        if not any(m['label']==label for m in manifest['models']): manifest['models'].append(existing);save_manifest()
                        continue
                    raise ValueError(f'invalid existing completed model: {label}')
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                model=Policy(inputs).to('cpu');opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
                generator=torch.Generator(device='cpu').manual_seed(seed)
                start_epoch=0;best=float('inf');best_epoch=-1;stale=0;history=[]
                if (path/'last.pt').exists():
                    state=torch.load(path/'last.pt',map_location='cpu',weights_only=True)
                    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);generator.set_state(state['generator'])
                    torch.set_rng_state(state['torch_rng']);start_epoch=state['epoch']+1;best=state['best'];best_epoch=state['best_epoch'];stale=state['stale'];history=state['history']
                train_x=torch.from_numpy(arrays['train'][0][:,:inputs]);train_y=torch.from_numpy(arrays['train'][1])
                val_x=torch.from_numpy(arrays['validation'][0][:,:inputs]);val_y=torch.from_numpy(arrays['validation'][1])
                started=time.perf_counter()
                for epoch in range(start_epoch,target_epochs):
                    if stale>=cfg['patience']: break
                    check_limits(mission)
                    t=time.perf_counter(); model.train(); permutation=torch.randperm(len(train_x),generator=generator)
                    total=0.
                    for ids in permutation.split(cfg['batch_size']):
                        opt.zero_grad(set_to_none=True);pred=model(train_x[ids]);loss=nn.functional.mse_loss(pred,train_y[ids]);loss.backward();opt.step()
                        total+=float(loss.detach())*len(ids)
                    model.eval()
                    with torch.inference_mode(): val=float(nn.functional.mse_loss(model(val_x),val_y))
                    if not np.isfinite(val): raise RuntimeError(f'non-finite validation loss for {label}')
                    if val < best-cfg['min_delta']:
                        best=val;best_epoch=epoch;stale=0;_atomic_torch_save(model.state_dict(),path/'best.pt')
                    else: stale+=1
                    history.append({'epoch':epoch,'train_mse':total/len(train_x),'validation_mse':val,'wall_seconds':time.perf_counter()-t})
                    _atomic_torch_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'generator':generator.get_state(),'torch_rng':torch.get_rng_state(),
                                        'epoch':epoch,'best':best,'best_epoch':best_epoch,'stale':stale,'history':history},path/'last.pt')
                    (path/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
                    if stale>=cfg['patience']: break
                model.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True));model.eval()
                outcome={}
                for split in ('train','validation','test'):
                    x,y=arrays[split]
                    with torch.inference_mode(): pred=model(torch.from_numpy(x[:,:inputs])).numpy()
                    outcome[split]=metrics(pred,y)
                metadata={'status':'completed','label':label,'inputs':inputs,'outputs':2,'activation':'SiLU','feature_schema':'v1',
                          'parameter_count':sum(p.numel() for p in model.parameters()),'seed':seed,'dataset_sha256':info['dataset_sha256'],
                          'checkpoint_sha256':sha256(path/'best.pt'),'scaler_mean':mean.tolist(),'scaler_std':std.tolist(),
                          'target_speed_cap_m_per_s':speed_cap,'best_epoch':best_epoch,'best_validation_mse':best,
                          'epochs_run':len(history),'last_session_seconds':time.perf_counter()-started,'device':'cpu','threads':cfg['cpu_threads'],'metrics':outcome}
                (path/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
                manifest['models'].append(metadata);save_manifest()
        manifest['status']='completed'
    except Exception as exc:
        manifest['status']='failed';manifest['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally: save_manifest()
    return run
