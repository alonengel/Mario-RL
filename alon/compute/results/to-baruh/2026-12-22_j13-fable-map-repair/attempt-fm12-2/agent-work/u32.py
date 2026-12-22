"""Unit 32: where is it on, and what would a veto of A through it change? Calls 4, 5, 6."""
import sys

import numpy as np

from conv import head
from make6 import build as build6
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
U = int(sys.argv[1]) if len(sys.argv) > 1 else 32
V = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
w6 = build6()
w7 = {k: v.copy() for k, v in w6.items()}
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
w7["8.weight"][A, U] -= np.float32(V)
print(f"W8[:, {U}] =", w6["8.weight"][:, U])
tot = {}
for call in (4, 5, 6):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    q6, h = head(w6, f)
    q7, _ = head(w7, f)
    x = t["x_before"]
    a = h[:, U]
    on = valid & (a > 0.5)
    A6, A7 = np.isin(q6.argmax(1), A), np.isin(q7.argmax(1), A)
    cats = {"standing": stand, "rising": rk >= 0, "air, lands next/in 2": (prel | prel2) & (rk < 0), "air, other": ~L["below"] & (rk < 0) & ~prel & ~prel2, "other": np.ones(len(x), bool)}
    done = np.zeros(len(x), bool)
    for k, m in cats.items():
        m = m & on & ~done
        done |= m
        d = tot.setdefault(k, {"n": 0, "act": [], "x": [], "lost": 0, "A6": 0})
        d["n"] += m.sum(); d["act"].append(a[m]); d["x"].append(x[m]); d["lost"] += (A6[m] & ~A7[m]).sum(); d["A6"] += A6[m].sum()
    tot.setdefault("all", 0)
    tot["all"] += valid.sum()
print(f"unit {U} on (>0.5), by situation; 'lost' = decisions that change from an A-action to another action with a veto of {V}:")
for k, d in tot.items():
    if k == "all" or d["n"] == 0:
        continue
    act, xs = np.concatenate(d["act"]), np.concatenate(d["x"])
    hist = np.bincount((xs // 100).astype(int), minlength=33)
    where = " ".join(f"{i}:{c}" for i, c in enumerate(hist) if c >= max(3, 0.05 * d["n"]))
    print(f"   {k:22s} n={d['n']:4d} activation pct [10, 50, 90] {np.percentile(act, [10, 50, 90])}  A before {d['A6']}, lost {d['lost']}  | x (hundreds): {where}")
