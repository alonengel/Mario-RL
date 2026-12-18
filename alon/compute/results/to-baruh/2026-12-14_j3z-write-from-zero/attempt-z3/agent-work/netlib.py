"""Helpers to write the hand-designed network. No training, no search: every weight is put there by a rule.

Layout of the network (see README):
  map (4,13,16) -> one-hot 16 ch (4*frame+class) -> conv1 3x3 pad1 (32) ReLU -> conv3 3x3 stride2 pad1 (64) ReLU
  -> flatten (c*56 + r*8 + col) -> Linear 512 ReLU -> Linear 2
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMP, SOL, ENE, MAR = 0, 1, 2, 3


def ch(frame, cls):
    return 4 * frame + cls


class Net:
    def __init__(self):
        self.w = {k: v.copy() for k, v in np.load(ROOT / "base.npz").items()}
        self.c1, self.c3, self.h = {}, {}, {}

    # ---- conv1: a detector on a 3x3 patch of the one-hot map ---------------------------------
    def conv1(self, name, taps, bias):
        """taps: (frame, class, drow, dcol, weight); drow/dcol in -1..1 = offset from the detector's own cell."""
        k = len(self.c1)
        assert k < 32, "out of conv1 channels"
        for f, c, di, dj, wt in taps:
            assert -1 <= di <= 1 and -1 <= dj <= 1
            self.w["1.weight"][k, ch(f, c), di + 1, dj + 1] += wt
        self.w["1.bias"][k] = bias
        self.c1[name] = k
        return k

    # ---- conv3 --------------------------------------------------------------------------------
    def conv3(self, name, taps, bias=0.0):
        """taps: (conv1 name, drow, dcol, weight): reads conv1 cell (2r+drow, 2c+dcol)."""
        k = len(self.c3)
        assert k < 64, "out of conv3 channels"
        for src, di, dj, wt in taps:
            self.w["3.weight"][k, self.c1[src], di + 1, dj + 1] += wt
        self.w["3.bias"][k] = bias
        self.c3[name] = k
        return k

    def conv3_sum(self, name, srcs):
        """A channel whose sum over all 7x8 cells equals the sum over the 13x16 map of the conv1 channels in
        srcs (dict name -> weight): per axis the kernel is [0.5, 1, 0.5], so every map cell is counted once
        (column 15 only half, Mario is never there). Only valid for non-negative sums."""
        k = len(self.c3)
        assert k < 64
        kern = np.outer([0.5, 1, 0.5], [0.5, 1, 0.5]).astype(np.float32)
        for src, wt in srcs.items():
            self.w["3.weight"][k, self.c1[src]] += wt * kern
        self.c3[name] = k
        return k

    # ---- linear 6 -----------------------------------------------------------------------------
    def hidden(self, name, terms, bias=0.0):
        """terms: (conv3 name, weight) = every cell of that channel, or (conv3 name, r, c, weight) = one cell."""
        k = len(self.h)
        assert k < 512, "out of hidden units"
        for t in terms:
            if len(t) == 2:
                c = self.c3[t[0]]
                self.w["6.weight"][k, c * 56:(c + 1) * 56] += t[1]
            else:
                c, r, col, wt = self.c3[t[0]], t[1], t[2], t[3]
                assert 0 <= r < 7 and 0 <= col < 8
                self.w["6.weight"][k, c * 56 + r * 8 + col] += wt
        self.w["6.bias"][k] = bias
        self.h[name] = k
        return k

    # ---- linear 8 -----------------------------------------------------------------------------
    def out(self, name, q1=0.0, q0=0.0):
        self.w["8.weight"][1, self.h[name]] += q1
        self.w["8.weight"][0, self.h[name]] += q0

    def save(self, path):
        w = {k: v.astype(np.float32) for k, v in self.w.items()}
        np.savez(path, **w)
        return w


def run(w, maps):
    """maps: (B,4,13,16) uint8 -> (q (B,2), hidden (B,512)) numpy, with the exact forward() of mario_tool."""
    import torch
    from mario_tool import forward

    with torch.no_grad():
        q, h = forward({k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in w.items()},
                       torch.from_numpy(np.asarray(maps, dtype=np.uint8)))
    return q.numpy(), h.numpy()
