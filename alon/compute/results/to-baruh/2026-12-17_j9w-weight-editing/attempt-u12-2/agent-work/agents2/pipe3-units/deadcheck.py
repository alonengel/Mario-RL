"""Max pre-activation of candidate dead units over all recorded states of calls 000-002 (current network)."""
import sys

import numpy as np

from common import NETS, load_call, load_net, pre

w = load_net(NETS[2])
cands = [int(u) for u in sys.argv[1].split(",")]
mx = np.full(len(cands), -1e9)
for c in (0, 1, 2):
    d = load_call(c)
    z = d["feat"] @ w["7.weight"][cands].T + w["7.bias"][cands]
    mx = np.maximum(mx, z.max(0))
for u, v in zip(cands, mx):
    print(f"unit {u}: max pre-activation {v:+.2f}  |W9 col| {np.abs(w['9.weight'][:, u]).max():.3f}")
