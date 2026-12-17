"""Verify an edited network with mario_tool.forward() on recorded 4-picture stacks (exact rows): compare greedy actions
of forward() with the numpy/feature-cache computation, on all changed states of trace 002 plus 200 random rows.
Usage: verify.py EDIT.npz"""
import sys

import numpy as np
import torch

from common import CUR, ME, ROOT, load_call, load_w, qh

sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (forward only; no game is played)

wn = load_w(ME / sys.argv[1])
wc = load_w(CUR)
d = load_call(2)
q0, _, _ = qh(wc, d["feat"])
q1, _, _ = qh(wn, d["feat"])
ex = d["exact"]
changed = np.flatnonzero(ex & (q0.argmax(1) != q1.argmax(1)))
rng = np.random.default_rng(0)
rand = rng.choice(np.flatnonzero(ex), 200, replace=False)
rows = np.unique(np.concatenate([changed, rand]))
stacks = torch.from_numpy(d["picture"][d["idx"][rows]].copy())
tw = {k: torch.from_numpy(v.copy()) for k, v in wn.items()}
with torch.no_grad():
    qf, _ = forward(tw, stacks)
qf = qf.numpy()
agree = (qf.argmax(1) == q1[rows].argmax(1)).mean()
print(f"rows checked {len(rows)} (changed {len(changed)}): greedy agreement forward vs cache {agree:.4f}, "
      f"max |dQ| {np.abs(qf - q1[rows]).max():.3f}")
