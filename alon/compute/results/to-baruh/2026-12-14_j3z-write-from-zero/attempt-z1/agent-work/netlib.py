"""Helpers to write hand-designed weights. Nothing here looks at scores or tries values: every number is passed in.

Layout used by all my networks
  conv1 filter = a local 3x3 feature of the one-hot map (channel = 4*frame + class)
  conv2 filter = either one of the 4 "phases" of a conv1 feature (lossless, full resolution: phase (a, b) of output
                 cell (r, c) is the conv1 cell (2r + a, 2c + b)) or the 2x2 sum (a count over the whole map once the
                 Linear layer adds the 56 cells)
  Linear 6 unit = one rule
"""
import numpy as np

EMPTY, SOLID, ENEMY, MARIO = 0, 1, 2, 3
ROWS, COLS = 13, 16


def ch(frame, cls):
    return 4 * frame + cls


class Net:
    def __init__(self):
        self.w = {"1.weight": np.zeros((32, 16, 3, 3), np.float32), "1.bias": np.zeros(32, np.float32),
                  "3.weight": np.zeros((64, 32, 3, 3), np.float32), "3.bias": np.zeros(64, np.float32),
                  "6.weight": np.zeros((512, 3584), np.float32), "6.bias": np.zeros(512, np.float32),
                  "8.weight": np.zeros((2, 512), np.float32), "8.bias": np.zeros(2, np.float32)}
        self.n1 = self.n2 = self.n6 = 0
        self.f1, self.full, self.pool, self.units = {}, {}, {}, {}

    # ---- conv1: feature = ReLU(bias + sum of taps); a tap is (frame, class, dy, dx, weight) ----
    def conv1(self, name, taps, bias=0.0):
        k = self.n1
        self.n1 += 1
        assert self.n1 <= 32
        for frame, cls, dy, dx, wt in taps:
            self.w["1.weight"][k, ch(frame, cls), dy + 1, dx + 1] += wt
        self.w["1.bias"][k] = bias
        self.f1[name] = k
        return k

    # ---- conv2 ----
    def pass_full(self, name):
        """4 filters: the conv1 feature at full resolution."""
        base = self.n2
        self.n2 += 4
        assert self.n2 <= 64
        for a in (0, 1):
            for b in (0, 1):
                self.w["3.weight"][base + 2 * a + b, self.f1[name], 1 + a, 1 + b] = 1.0
        self.full[name] = base
        return base

    def pass_pool(self, name):
        """1 filter: sum of the conv1 feature over each 2x2 block (every cell is counted exactly once)."""
        k = self.n2
        self.n2 += 1
        assert self.n2 <= 64
        self.w["3.weight"][k, self.f1[name], 1:3, 1:3] = 1.0
        self.pool[name] = k
        return k

    # ---- index of a flattened feature ----
    def at(self, name, y, x):
        """Index (in the 3584 features) of conv1 feature `name` at map cell (y, x); None when off the map."""
        if not (0 <= y < ROWS and 0 <= x < COLS):
            return None
        c2 = self.full[name] + 2 * (y % 2) + (x % 2)
        return c2 * 56 + (y // 2) * 8 + (x // 2)

    def count(self, name):
        """Indices whose sum is the count of conv1 feature `name` over the whole map."""
        k = self.pool[name]
        return list(range(k * 56, k * 56 + 56))

    # ---- Linear 6: unit = ReLU(bias + sum of weights), then Linear 8 ----
    def unit(self, name, terms, bias, out):
        """terms: list of (feature index or None, weight). out: weight on Q[1] (Q[0] stays 0)."""
        k = self.n6
        self.n6 += 1
        assert self.n6 <= 512
        for idx, wt in terms:
            if idx is not None:
                self.w["6.weight"][k, idx] += wt
        self.w["6.bias"][k] = bias
        self.w["8.weight"][1, k] = out
        self.units[name] = k
        return k

    def save(self, path, q1_bias):
        self.w["8.bias"][1] = q1_bias
        for v in self.w.values():
            assert v.dtype == np.float32 and np.isfinite(v).all()
        np.savez(path, **self.w)
        print("saved", path, "| conv1 filters", self.n1, "| conv2 filters", self.n2, "| units", self.n6)


def stacks_from_trace(path):
    """(maps (N, 4, 13, 16) uint8, row indices) for all recorded decisions that have 3 recorded predecessors."""
    t = np.load(path)
    ep, pic = t["episode"], t["picture"]
    idx = np.array([i for i in range(3, len(ep)) if ep[i - 3] == ep[i]])
    maps = np.stack([pic[idx - 3], pic[idx - 2], pic[idx - 1], pic[idx]], axis=1)
    return maps, idx, t


def run_forward(w, maps):
    import sys
    from pathlib import Path

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mario_tool import forward

    with torch.no_grad():
        q, h = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(maps))
    return q.numpy(), h.numpy()
