"""Compare greedy actions of two networks on recorded states, listing changed decisions with context.
python interplay.py REF.npz NEW.npz [--call C] [--xmin X --xmax X]"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]

p = argparse.ArgumentParser()
p.add_argument("ref")
p.add_argument("new")
p.add_argument("--call", type=int, default=0)
p.add_argument("--xmin", type=int, default=0)
p.add_argument("--xmax", type=int, default=99999)
p.add_argument("--limit", type=int, default=80)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / f"{a.call:03d}" / "trace.npz")
c = np.load(ROOT / "work" / "cache" / f"feat{a.call:03d}.npz")
feat, exact = c["feat"].astype(np.float32), c["exact"]


def q(w):
    h = np.maximum(feat @ w["7.weight"].T + w["7.bias"], 0)
    return h @ w["9.weight"].T + w["9.bias"]


r, n = dict(np.load(a.ref)), dict(np.load(a.new))
q0, q1 = q(r), q(n)
a0, a1 = q0.argmax(1), q1.argmax(1)
x, ep, st, rnd = t["x_before"], t["episode"], t["step"], t["random"]
m = exact & (a0 != a1) & (x >= a.xmin) & (x <= a.xmax)
print(f"changed: {m.sum()} (of {(exact & (x >= a.xmin) & (x <= a.xmax)).sum()} exact states in x range)")
for i in np.flatnonzero(m)[: a.limit]:
    s0 = np.sort(q0[i])[::-1]
    s1 = np.sort(q1[i])[::-1]
    print(f"  ep {ep[i]:2d} step {st[i]:4d} x {x[i]:4d} {'(rand) ' if rnd[i] else ''}{NAMES[a0[i]]:6s} -> {NAMES[a1[i]]:6s}"
          f" maxQ {q0[i].max():6.1f} gap_ref {s0[0]-s0[1]:.2f} gap_new {s1[0]-s1[1]:.2f}")
