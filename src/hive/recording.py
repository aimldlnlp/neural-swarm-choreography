"""Read legacy full and compact physical rollout archives."""
from contextlib import contextmanager

import numpy as np


class Recording:
    def __init__(self, archive, agents):
        self.archive = archive
        self.agents = agents
        self.files = archive.files

    def __getitem__(self, name):
        if name not in self.files and name in ('positions', 'velocities'):
            source = 'qpos' if name == 'positions' else 'qvel'
            data = self.archive[source]
            if data.ndim != 2 or data.shape[1] != self.agents * 2:
                raise ValueError('state shape cannot reconstruct planar agent coordinates')
            return data.reshape(-1, self.agents, 2)
        return self.archive[name]


@contextmanager
def open_recording(path, agents):
    with np.load(path, allow_pickle=False) as archive:
        yield Recording(archive, agents)
