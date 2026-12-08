"""CPU checkpoint loading and shared batched inference."""
import json
from pathlib import Path

import numpy as np
import torch

from hive.dataset import normalize, sha256
from hive.simulation.world import clip_norm
from hive.training import Policy


class Student:
    def __init__(self, directory: Path, expected_speed_cap: float, expected_dataset_sha256: str | None = None):
        torch.set_num_threads(1)
        directory = Path(directory)
        metadata = json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('status') != 'completed' or metadata.get('feature_schema') != 'v1' or metadata.get('inputs') not in (6,26):
            raise ValueError('incompatible checkpoint metadata')
        if metadata.get('outputs') != 2 or metadata.get('activation') != 'SiLU' or metadata.get('target_speed_cap_m_per_s') != expected_speed_cap:
            raise ValueError('checkpoint architecture or speed limit mismatch')
        if expected_dataset_sha256 is not None and metadata.get('dataset_sha256') != expected_dataset_sha256:
            raise ValueError('checkpoint dataset fingerprint mismatch')
        if sha256(directory/'best.pt') != metadata.get('checkpoint_sha256'):
            raise ValueError('checkpoint fingerprint mismatch')
        self.inputs = metadata['inputs']
        self.speed_cap = expected_speed_cap
        self.mean = np.asarray(metadata['scaler_mean'],dtype=np.float32)
        self.std = np.asarray(metadata['scaler_std'],dtype=np.float32)
        if self.mean.shape != (26,) or self.std.shape != (26,) or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std<=0):
            raise ValueError('invalid checkpoint scaler')
        self.model = Policy(self.inputs).to('cpu')
        self.model.load_state_dict(torch.load(directory/'best.pt',map_location='cpu',weights_only=True),strict=True)
        self.model.eval()
        self.metadata = metadata

    def predict_raw(self, observations) -> np.ndarray:
        x = np.asarray(observations,dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 26 or not np.isfinite(x).all() or not np.isin(x[:,22:26],(0,1)).all():
            raise ValueError('observations must be finite [N,26] with binary masks')
        scaled=normalize(x,self.mean,self.std)
        with torch.inference_mode():
            output=self.model(torch.from_numpy(scaled[:,:self.inputs])).numpy()
        if not np.isfinite(output).all():
            raise RuntimeError('student produced non-finite output')
        return output

    def predict(self, observations) -> np.ndarray:
        return clip_norm(self.predict_raw(observations).astype(np.float64),self.speed_cap).astype(np.float32)
