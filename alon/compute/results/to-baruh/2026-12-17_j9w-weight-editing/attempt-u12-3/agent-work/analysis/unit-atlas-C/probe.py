"""Occlusion + motion probes on recorded inputs for the picked rows (no weight change, no game play).
For each picked row: pre-activations of my units for
  base     : the real 4-picture input
  occl[k]  : a 7x7-pixel patch k of a 12x12 grid set to sky grey (137) in all 4 pictures
  static   : 4 copies of the newest picture (no motion)
  reversed : the 4 pictures in reversed time order
Writes probe.npz. Run from the packet folder."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from alib import HERE, ROOT, UNITS, load_trace, load_weights, stack_index

t, _ = load_trace(0)
w = load_weights(ROOT / "base.npz")
idx, valid, _ = stack_index(t)
picks = json.loads((HERE / "picks.json").read_text())
prow = sorted({r for u in picks.values() for r in u["top"] + u["weak"]})
assert valid[prow].all()
tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
W7u = torch.from_numpy(w["7.weight"][UNITS])
b7u = torch.from_numpy(w["7.bias"][UNITS])
P, G = 7, 12  # patch size, grid


def pre_act(x):
    x = x.float().div_(255.0)
    x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
    x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
    x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
    return x @ W7u.T + b7u


torch.set_num_threads(4)
base, occl, static, rev = [], [], [], []
with torch.no_grad():
    for n, r in enumerate(prow):
        s = torch.from_numpy(t["picture"][idx[r]])  # (4,84,84) uint8
        batch = [s]
        for k in range(G * G):
            gy, gx = divmod(k, G)
            o = s.clone()
            o[:, gy * P:(gy + 1) * P, gx * P:(gx + 1) * P] = 137
            batch.append(o)
        batch.append(s[3:4].repeat(4, 1, 1))
        batch.append(s.flip(0))
        z = pre_act(torch.stack(batch)).numpy()
        base.append(z[0])
        occl.append(z[1:1 + G * G])
        static.append(z[1 + G * G])
        rev.append(z[2 + G * G])
        if n % 50 == 0:
            print(n, len(prow))
base = np.array(base)
# sanity: base pre-activation vs recorded hidden
hrec = t["hidden"][prow][:, UNITS].astype(np.float32)
print("max |relu(base) - recorded|:", np.abs(np.maximum(base, 0) - hrec).max())
np.savez(HERE / "probe.npz", rows=np.array(prow), units=np.array(UNITS), base=base, occl=np.array(occl),
         static=np.array(static), rev=np.array(rev))
print("saved", len(prow), "rows")
