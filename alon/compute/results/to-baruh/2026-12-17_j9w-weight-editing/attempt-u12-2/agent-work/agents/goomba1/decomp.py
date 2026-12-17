"""goomba1: decompose Q[chosen A-action] - Q[R+B] at decisive decisions into bias + per-unit contributions.
Prints top contributing units per decision, plus activations of selected units."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
L = np.load(OUT / "loc.npz")
G = np.load(OUT / "groups.npz")
gap = G["gap"]
bot = L["m_bot"]
SEL = [89, 447, 15, 339, 343, 139, 432, 213, 448, 227, 70, 20]


def show(e, s0, s1, label):
    print(f"--- ep {e} ({label})")
    for s in range(s0, s1 + 1):
        w_ = np.flatnonzero((ep == e) & (step == s))
        if not len(w_):
            continue
        i = w_[0]
        a_best = int(np.argmax(np.where(HASA, q[i], -1e9)))
        n_best = int(np.argmax(np.where(~HASA, q[i], -1e9)))
        d = W9[a_best] - W9[3]
        c = H[i] * d
        top = np.argsort(-np.abs(c))[:6]
        st = "G" if bot[i] >= 71 else f"air{72 - bot[i]}"
        print(f"  s{s} x{x[i]} {st:5s} gap {gap[i]:5.1f} act {NAMES[act[i]]}{'*' if rnd[i] else ''}: Q[{NAMES[a_best]}]-Q[Rb] = {q[i][a_best] - q[i][3]:+6.2f} "
              f"(bias {b9[a_best] - b9[3]:+.2f}); best noA {NAMES[n_best]} ({q[i][n_best] - q[i][3]:+.2f} vs Rb) | top units: "
              + " ".join(f"{h}:{c[h]:+.1f}" for h in top))
        print("      sel acts: " + " ".join(f"{h}:{H[i, h]:.1f}" for h in SEL))


show(11, 33, 37, "victim, TA air6 at s34")
show(16, 44, 48, "victim, TA air6 at s45")
show(8, 37, 43, "victim, TA air16 at s38")
show(27, 37, 43, "victim, TA air16 at s38")
show(0, 41, 46, "victim, TA air13 at s42")
show(1, 39, 42, "survivor, landed s40 then trigger")
show(22, 40, 43, "survivor, landed s41 then trigger")
show(19, 35, 38, "survivor, small trigger margin")
show(10, 52, 56, "survivor, airborne at gap 70, pressed at gap 46")
