"""goomba1: per-activation R+A+B penalty needed to flip each decision changed by the unit-122 variant, plus the targets,
computed from recomputed base Q (cached features)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x = t["episode"], t["step"], t["x_before"]
F = np.load(ROOT / "work" / "cache" / "feat000.npz")
w = {k: v.astype(np.float32) for k, v in np.load(ROOT / "base.npz").items()}
items = [(0, 44), (7, 30), (7, 31), (7, 32), (8, 41), (11, 35), (16, 46), (27, 41),
         (9, 105), (10, 311), (17, 231), (17, 236), (17, 238), (18, 120), (18, 123), (20, 114), (24, 214)]
for e, s in items:
    i = np.flatnonzero((ep == e) & (step == s))[0]
    f = F["feat"][i].astype(np.float32)
    h = np.maximum(f @ w["7.weight"].T + w["7.bias"], 0)
    qq = h @ w["9.weight"].T + w["9.bias"]
    o = np.argsort(-qq)
    m = qq[4] - np.max(np.delete(qq, 4))
    run = NAMES[[k for k in o if k != 4][0]]
    print(f"ep {e:2d} s{s:4d} x{x[i]:5d} greedy {NAMES[o[0]]:>3s} Rab-margin {m:+.2f} runner {run:>3s} h122 {h[122]:6.2f} h139 {h[139]:6.2f} need122 {m / max(h[122], 1e-6):.3f}")
