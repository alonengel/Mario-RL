"""For a candidate, list changed non-LOW rows with jump phase (jump-phase labels) and A state of the previous action.
python phase_of_changes.py CAND.npz"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
PH = {0: "G", 1: "U", 2: "D", 3: "apx", 4: "?"}
cand = load_weights(sys.argv[1])
base = load_weights(ROOT / "base.npz")
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
rows, h = z["rows"], z["h"].astype(np.float64)
t, _ = load_trace(0)
lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
phase = lab["phase"]
qb = h @ base["9.weight"].T.astype(np.float64) + base["9.bias"]
qc = h @ cand["9.weight"].T.astype(np.float64) + cand["9.bias"]
ab, ac = qb.argmax(1), qc.argmax(1)
qmax = qb.max(1)
ep, act, x = t["episode"], t["action"], t["x_before"]
counts = {}
for j in np.flatnonzero((ab != ac) & (qmax > 5)):
    r = rows[j]
    prevA = HAS_A[act[r - 1]] if r > 0 and ep[r - 1] == ep[r] else False
    kind = f"{PH[int(phase[r])]} prevA={int(prevA)} {NAMES[ab[j]]}->{NAMES[ac[j]]}"
    counts[kind] = counts.get(kind, 0) + 1
    if "--list" in sys.argv:
        print(f"ep {ep[r]:2d} x {x[r]:4d} phase {PH[int(phase[r])]:3s} prevA {int(prevA)} {NAMES[ab[j]]:6s}->{NAMES[ac[j]]:6s} Qmax {qmax[j]:5.1f}")
for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
    print(f"{v:4d}  {k}")
