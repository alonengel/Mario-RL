"""List every normal-state (maxQ>40) greedy change of V1 and of the detector variant, with context."""
import numpy as np
from common import NAMES, OUT
from evaltool import evaluate, data

SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
d = data()
x, ep, step, act, rnd = d["x"], d["ep"], d["step"], d["act"], d["rnd"]
Qb = d["Qb"]
for name in ("v1_RA_delta0.05.npz", "detector_theta20_c0.1.npz"):
    wn = dict(np.load(OUT / name))
    out = evaluate(wn, name, verbose=False)
    gb, gn, cls = out["gb"], out["gn"], out["cls"]
    idx = np.flatnonzero((cls == 2) & (gb != gn))
    print(f"\n== {name}: {len(idx)} normal-state changes")
    for i in idx:
        m = np.flatnonzero((ep == ep[i]) & (step >= step[i] - 3) & (step <= step[i] + 3))
        ctx = " ".join(f"{x[j]}:{SHORT[act[j]]}{'*' if rnd[j] else ''}" for j in m)
        print(f"   ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} maxQ {Qb[i].max():5.1f} {NAMES[gb[i]]}->{NAMES[gn[i]]}   context(taken): {ctx}")
