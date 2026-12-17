"""Need statistics for E1-type edits on the step-1 network (try1).
For situations (rows) of both calls, the amount delta that must be added to 9.weight[ACTION, UNIT] so that ACTION beats
every other action: need = (Q_top_other - Q_action) / h_unit (with try1's exact Q and hidden).
Situations:
  P4JUMP: standing jump from the pipe-4 base: take-off+1..+4 (A held since the take-off, x 894-899)
  P3JUMP: same at the pipe-3 base (x 718-723)
  P2JUMP: same at the pipe-2 base (x 589-594)
  P4BASE_L / P3BASE_L / P2BASE_L: on the ground at the base window, try1 greedy is a LEFT action
  P4BASE / P3BASE / P2BASE: all on-ground base rows
  GAP34_GND_L: on the ground x 770-887, greedy left, q<10
Usage: python p12_need.py [ACTION] [UNIT]    (default 2 367 = R+A via unit 367)"""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A, HOLDS_L, HERE

A = int(sys.argv[1]) if len(sys.argv) > 1 else 2
U = int(sys.argv[2]) if len(sys.argv) > 2 else 367
for call in (0, 1):
    res, tr, z = load(call)
    c = np.load(HERE / f"cache_{call:03d}.npz")
    rows = c["rows"]
    Q = c["Q_try1"].astype(np.float64)
    H = c["H_try1"].astype(np.float64)
    g = Q.argmax(1)
    xb = tr["x_before"][rows]
    ep, st = tr["episode"][rows], tr["step"][rows]
    og = z["on_ground"][rows].astype(bool)
    rb = z["mario_row_bottom"][rows]
    # take-off index per row: rows k after a jump_start with A held since
    js = z["jump_start"]
    act = tr["action"]
    kjump = np.full(len(rows), -1)
    x0 = np.full(len(rows), -1)
    for p, i in enumerate(rows):
        for k in range(1, 5):
            j = i - k
            if j < 0 or tr["episode"][j] != tr["episode"][i]:
                break
            if not HOLDS_A[act[j]]:
                break
            if js[j]:
                kjump[p] = k
                x0[p] = tr["x_before"][j]
                break
    sits = {
        "P4JUMP": (kjump >= 1) & (x0 >= 894) & (x0 <= 899),
        "P3JUMP": (kjump >= 1) & (x0 >= 718) & (x0 <= 723),
        "P2JUMP": (kjump >= 1) & (x0 >= 589) & (x0 <= 594),
        "P4BASE": og & (xb >= 886) & (xb <= 899) & (rb >= 66),
        "P3BASE": og & (xb >= 712) & (xb <= 723) & (rb >= 66),
        "P2BASE": og & (xb >= 584) & (xb <= 594) & (rb >= 66),
    }
    for nm in ("P4BASE", "P3BASE", "P2BASE"):
        sits[nm + "_L"] = sits[nm] & HOLDS_L[g]
    sits["GAP34_GND_L"] = og & (xb >= 770) & (xb < 886) & HOLDS_L[g] & (Q.max(1) < 10)
    print(f"\n=== call {call}: need for {SHORT[A]} via unit {U} (try1) ===")
    for nm, m in sits.items():
        idx = np.flatnonzero(m)
        if not idx.size:
            print(f"  {nm:12s} n=0")
            continue
        other = Q[idx].copy()
        other[:, A] = -1e9
        need = (other.max(1) - Q[idx, A]) / np.maximum(H[idx, U], 1e-6)
        already = (g[idx] == A).mean()
        hv = H[idx, U]
        pct = np.percentile(need, [50, 75, 90, 95, 100])
        print(f"  {nm:12s} n={len(idx):4d} greedy=={SHORT[A]} {already*100:5.1f}%  h{U} median {np.median(hv):5.1f} (min {hv.min():4.1f})"
              f"  need p50/75/90/95/max {' '.join(f'{v:+.3f}' for v in pct)}")
        if nm in ("P4JUMP", "P3JUMP", "P2JUMP", "P4BASE_L", "P3BASE_L"):
            for p in idx:
                if g[p] != A:
                    o = Q[p].copy()
                    o[A] = -1e9
                    print(f"      ep {ep[p]:2d} s {st[p]:4d} x {xb[p]} k{kjump[p]} row {rb[p]}: greedy {SHORT[g[p]]} gap to {SHORT[A]} "
                          f"{o.max()-Q[p, A]:+.2f}, h{U} {H[p, U]:.1f}, need {(o.max()-Q[p, A])/max(H[p, U], 1e-6):+.3f}")
