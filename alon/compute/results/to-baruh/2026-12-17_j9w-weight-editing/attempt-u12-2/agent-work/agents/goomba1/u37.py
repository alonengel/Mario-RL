"""goomba1: lever 'unit 37 -> lower Q[R+A+B]'. For every non-random decision where R+A+B is greedy and unit 37 > 0,
report the margin of R+A+B over the runner-up and the required change per unit activation (margin / act37).
Classify decisions: early jump start (on ground, A released before, x<240), hold (A held before), other."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
L = np.load(OUT / "loc.npz")
bot = L["m_bot"]
first = np.r_[True, ep[1:] != ep[:-1]]
prevA = np.r_[False, HASA[act[:-1]]] & ~first
greedy = q.argmax(1)
a37 = H[:, 37]
m = (greedy == 4) & (a37 > 0)
q2 = q.copy(); q2[:, 4] = -1e9
runner = q2.argmax(1)
margin = q[:, 4] - q2.max(1)
need = margin / np.maximum(a37, 1e-6)
print(f"decisions with greedy R+A+B and unit37>0: {m.sum()} (of {(greedy == 4).sum()} greedy R+A+B)")
cats = {}
for i in np.flatnonzero(m):
    onground = (100 <= x[i] <= 430) and bot[i] >= 71
    if prevA[i]:
        c = "hold"
    else:
        c = "start"
    key = (c, "x<240" if x[i] < 240 else ("240-430" if x[i] <= 430 else ">430"))
    cats.setdefault(key, []).append(i)
for key, idx in sorted(cats.items()):
    idx = np.array(idx)
    print(f"\n{key}: n={len(idx)}; required change per activation (margin/act37): "
          f"min {need[idx].min():.3f} p25 {np.percentile(need[idx], 25):.3f} median {np.median(need[idx]):.3f}")
    for i in idx[np.argsort(need[idx])][:12]:
        print(f"   ep {ep[i]:2d} s{step[i]:4d} x{x[i]:5d} rnd {int(rnd[i])} act37 {a37[i]:5.2f} margin {margin[i]:5.2f} need {need[i]:.3f} runner {NAMES[runner[i]]:>3s} max_x {res['episodes'][ep[i]]['max_x']}")
np.save(OUT / "u37_need.npy", np.stack([np.flatnonzero(m), need[m]]))
