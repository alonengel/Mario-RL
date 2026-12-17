"""Per-unit contributions to Q[a1]-Q[a2] for selected states.  python contrib.py A1 A2 EP:STEP[,EP:STEP...] [--ref EP:STEP,...]
Prints the top units by |contribution| for the mean of the selected states, and, if --ref given, the difference
(selected - ref)."""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
p = argparse.ArgumentParser()
p.add_argument("a1", type=int)
p.add_argument("a2", type=int)
p.add_argument("states")
p.add_argument("--ref", default="")
p.add_argument("--top", type=int, default=20)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
ep, step = t["episode"], t["step"]
H = t["hidden"].astype(np.float32)


def idx(s):
    out = []
    for tok in s.split(","):
        e, st = tok.split(":")
        out.append(np.flatnonzero((ep == int(e)) & (step == int(st)))[0])
    return np.array(out)


d = W9[a.a1] - W9[a.a2]
I = idx(a.states)
C = H[I] * d[None, :]
print(f"Q[{SHORT[a.a1]}]-Q[{SHORT[a.a2]}] per state:", " ".join(f"{v:.2f}" for v in C.sum(1) + b9[a.a1] - b9[a.a2]))
mc = C.mean(0)
if a.ref:
    J = idx(a.ref)
    Cr = H[J] * d[None, :]
    print(f"ref states:", " ".join(f"{v:.2f}" for v in Cr.sum(1) + b9[a.a1] - b9[a.a2]))
    diff = mc - Cr.mean(0)
    order = np.argsort(-np.abs(diff))[: a.top]
    print(" unit  dW9    meanH(sel) meanH(ref)  contrib(sel) contrib(ref)  diff")
    for u in order:
        print(f" {u:4d} {d[u]:7.3f}  {H[I, u].mean():8.2f} {H[J, u].mean():8.2f}   {mc[u]:8.2f}   {Cr.mean(0)[u]:8.2f}  {diff[u]:7.2f}")
else:
    order = np.argsort(-np.abs(mc))[: a.top]
    print(" unit  dW9    meanH  contrib")
    for u in order:
        print(f" {u:4d} {d[u]:7.3f} {H[I, u].mean():8.2f} {mc[u]:8.2f}")
