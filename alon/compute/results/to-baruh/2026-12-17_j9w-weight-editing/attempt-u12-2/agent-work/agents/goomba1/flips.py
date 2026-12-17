"""goomba1: offline check of an edit given as a list of (array, index, delta) on base.npz, using the cached conv features.
Recomputes Q for all recorded states (exact rows; inexact rows use trace hidden/q only for reference), lists every decision
whose greedy action changes, with situation info. python flips.py EDITSPEC
EDITSPEC examples: "9.weight:4:122:-0.2"  (array:row:col:delta), several separated by ';'."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
F = np.load(ROOT / "work" / "cache" / "feat000.npz")
feat, exact = F["feat"], F["exact"]
L = np.load(OUT / "loc.npz")
bot = L["m_bot"]
G = np.load(OUT / "groups.npz")
gap = G["gap"]
w0 = {k: v.astype(np.float32) for k, v in np.load(ROOT / "base.npz").items()}
w1 = {k: v.copy() for k, v in w0.items()}
for spec in sys.argv[1].split(";"):
    parts = spec.split(":")
    if parts[0] in ("7.weight", "9.weight"):
        arr, r, c, d = parts[0], int(parts[1]), int(parts[2]), float(parts[3])
        w1[arr][r, c] += np.float32(d)
    else:
        arr, r, d = parts[0], int(parts[1]), float(parts[2])
        w1[arr][r] += np.float32(d)


def Q(w):
    out = np.zeros((len(feat), 12), np.float32)
    for s in range(0, len(feat), 2048):
        f = feat[s:s + 2048].astype(np.float32)
        h = np.maximum(f @ w["7.weight"].T + w["7.bias"], 0)
        out[s:s + 2048] = h @ w["9.weight"].T + w["9.bias"]
    return out


q0, q1 = Q(w0), Q(w1)
g0, g1 = q0.argmax(1), q1.argmax(1)
print("check: recomputed base Q vs trace on exact rows: max |dq| = %.2e" % np.abs(q0[exact] - q[exact]).max())
first = np.r_[True, ep[1:] != ep[:-1]]
prevA = np.r_[False, HASA[act[:-1]]] & ~first
ch = np.flatnonzero((g0 != g1) & ~rnd)
print(f"greedy action changes on non-random decisions: {len(ch)} (exact rows {exact[ch].sum()})")
byx = {}
for i in ch:
    b = "x<240" if x[i] < 240 else ("240-330" if x[i] <= 330 else ("330-600" if x[i] < 600 else ("600-1000" if x[i] < 1000 else ">=1000")))
    byx[b] = byx.get(b, 0) + 1
print("by x range:", byx)
for i in ch:
    st = "-" if not (100 <= x[i] <= 430) else ("?" if bot[i] < 0 else ("G" if bot[i] >= 71 else f"air{72 - bot[i]}"))
    kind = "A->noA" if HASA[g0[i]] and not HASA[g1[i]] else ("noA->A" if HASA[g1[i]] and not HASA[g0[i]] else "same-A-status")
    print(f"  ep {ep[i]:2d} (max {res['episodes'][ep[i]]['max_x']:4d}) s{step[i]:4d} x{x[i]:5d} {st:6s} gap {gap[i]:6.1f} prevA {int(prevA[i])} "
          f"{NAMES[g0[i]]:>3s} -> {NAMES[g1[i]]:>3s} ({kind}) margin was {q0[i][g0[i]] - q0[i][g1[i]]:+.2f}, now {q1[i][g1[i]] - q1[i][g0[i]]:+.2f}")
