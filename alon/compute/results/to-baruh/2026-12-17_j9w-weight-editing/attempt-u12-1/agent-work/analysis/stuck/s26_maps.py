"""Where on the screen do the stuck units look? For unit u, the pre-activation is sum over (channel, row, col) of
W7[u, c*49+r*7+col] * feature[c, r, col] + b7[u]. Summing over channels gives a 7x7 map of contributions
(row 0 = top of the screen, col 0 = left; one cell ~ 12x12 picture pixels). Mean maps per situation.
Usage: python work/analysis/stuck/s26_maps.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, base, obs_for  # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import features  # noqa: E402

np.set_printoptions(precision=1, suppress=True, linewidth=160)
D = load(0)
w = base()
W7, b7 = w["7.weight"], w["7.bias"]
rng = np.random.default_rng(0)
sits = ["P2TOP", "P3BASE", "EDGE812", "APP_P3", "NORMAL"]
pick = {}
for s in sits:
    idx = np.flatnonzero(D["lab"] == s)
    pick[s] = np.sort(rng.choice(idx, size=min(300, len(idx)), replace=False))
allrows = np.concatenate([pick[s] for s in sits])
F = features(w, obs_for(D["tr"], D["rows"][allrows]))
off = 0
Fs = {}
for s in sits:
    Fs[s] = F[off:off + len(pick[s])]
    off += len(pick[s])
for u in (367, 379, 349):
    print(f"===== unit {u} (bias {b7[u]:+.3f}); mean contribution map per situation (sum over 64 channels), and total")
    for s in sits:
        contrib = (Fs[s] * W7[u][None, :]).reshape(-1, 64, 7, 7).sum(1).mean(0)
        print(f"--- {s}: mean pre-activation {contrib.sum() + b7[u]:.2f}; mean h {np.maximum(D['H'][pick[s], u], 0).mean():.2f}")
        print(contrib)
