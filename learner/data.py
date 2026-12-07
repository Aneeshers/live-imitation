import numpy as np

from episode import action_windows


def normalize(x, stats):
    return ((x - np.asarray(stats['mean'])) / np.asarray(stats['std'])).astype(np.float32)


def bc_rows(ep, norm, H):
    """One BC row per human row: its image, normalized qpos and the normalized H-step human action chunk."""
    starts = np.flatnonzero(ep['human'])
    actions, valid = action_windows(ep, starts, H)
    return dict(images=ep['image'][starts], qpos=normalize(ep['qpos'][starts], norm['qpos']),
                actions=normalize(actions, norm['action']), valid=valid)


class Rows:
    """Host-RAM table of equal-keyed rows that grows by doubling; sample() draws uniform rows."""
    def __init__(self, seed=0):
        self.data, self.n = None, 0
        self.rng = np.random.default_rng(seed)

    def add(self, rows):
        k = len(next(iter(rows.values())))
        if self.data is None:
            self.data = {key: np.empty((max(1024, 2 * k),) + v.shape[1:], v.dtype) for key, v in rows.items()}
        cap = len(next(iter(self.data.values())))
        if self.n + k > cap:
            new = max(2 * cap, self.n + k)
            self.data = {key: np.concatenate([v[:self.n], np.empty((new - self.n,) + v.shape[1:], v.dtype)])
                         for key, v in self.data.items()}
        for key, v in rows.items():
            self.data[key][self.n:self.n + k] = v
        self.n += k

    def __len__(self):
        return self.n

    def sample(self, size):
        idx = np.sort(self.rng.integers(0, self.n, size))
        return {k: v[idx] for k, v in self.data.items()}
