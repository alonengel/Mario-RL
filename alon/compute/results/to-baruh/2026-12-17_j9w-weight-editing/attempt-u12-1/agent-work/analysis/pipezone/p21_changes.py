"""List the decisions a candidate changes relative to try1 (both calls), optionally only A-status flips and/or
excluding stuck rows (try1 qmax < 5).
Usage: python p21_changes.py FILE.npz [--aflip] [--nostuck] [--call C]"""
import sys
import numpy as np
from pzc import load, HERE, ROOT, SHORT, HOLDS_A, qh, obs_for, load_weights, apref

path = sys.argv[1]
aflip = "--aflip" in sys.argv
nostuck = "--nostuck" in sys.argv
only = int(sys.argv[sys.argv.index("--call") + 1]) if "--call" in sys.argv else None
w = load_weights(ROOT / path)
for call in (0, 1):
    if only is not None and call != only:
        continue
    res, tr, z = load(call)
    c = np.load(HERE / f"cache_{call:03d}.npz")
    rows = c["rows"]
    q0 = c["Q_try1"]
    q1, _ = qh(w, obs_for(tr, rows))
    g0, g1 = q0.argmax(1), q1.argmax(1)
    ch = g0 != g1
    if aflip:
        ch &= HOLDS_A[g0] != HOLDS_A[g1]
    if nostuck:
        ch &= q0.max(1) >= 5
    print(f"=== call {call}: {ch.sum()} rows")
    for p in np.flatnonzero(ch):
        i = rows[p]
        fl = "G" if z["on_ground"][i] else ("^" if z["ascending"][i] else ("v" if z["descending"][i] else "-"))
        print(f"  ep {tr['episode'][i]:2d} s {tr['step'][i]:4d} x {tr['x_before'][i]:4d} row {z['mario_row_bottom'][i]:3d}{fl} a_run {z['a_run'][i]:2d}"
              f" taken {SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} | try1 {SHORT[g0[p]]:3s} (aP {apref(q0[p])[0]:+.2f}, q {q0[p].max():6.1f})"
              f" -> {SHORT[g1[p]]:3s} (aP {apref(q1[p])[0]:+.2f}) | max x of game {res['episodes'][int(tr['episode'][i])]['max_x']}")
