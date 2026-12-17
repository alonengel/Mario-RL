"""Quick linear what-if (no file written): add a thresholded copy relu(pre_U - T) of unit U with pushes on chosen actions
to the cached step-2 Q of calls 0-3 (exact: layer 9 is linear and the copy only adds a term). Prints the changed
non-random decisions by zone and lists the pair-zone ones. Used only to check a few hand-designed candidates before
writing their files; the files are then replayed with the exact forward (r01_replay.py).
Usage: python work/analysis/pairs/a17_whatif.py U T A1:W1[,A2:W2...] [--list]"""
import sys
import numpy as np
from pairlib import load, short, a_pref, HERE, A_ACT, L_ACT

u, T = int(sys.argv[1]), float(sys.argv[2])
pushes = {int(a): float(w) for a, w in (s.split(":") for s in sys.argv[3].split(","))}
lst = "--list" in sys.argv
HA = np.isin(np.arange(12), A_ACT)
HL = np.isin(np.arange(12), L_ACT)
ZONES = [("START", 0, 200), ("G1", 200, 330), ("BRICKS", 330, 430), ("PIPES", 430, 740), ("G34", 740, 900),
         ("PIT1", 900, 1140), ("MID", 1140, 1290), ("PIT2", 1290, 1424), ("PAIR", 1424, 1545), ("LATE", 1545, 9999)]
dcz = dict(np.load(HERE / "dc_all.npz", allow_pickle=True))
off = 0
for call in range(4):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    h = np.maximum(c["pre"][:, u] - T, 0)
    q1 = c["q"].astype(np.float64).copy()
    for a, w in pushes.items():
        q1[:, a] += w * h
    g0, g1 = c["q"].argmax(1), q1.argmax(1)
    rnd = tr["random"][rows]
    ch = (g0 != g1) & ~rnd
    x = tr["x_before"][rows]
    dc1 = dcz["dc1"][off:off + len(rows)]
    off += len(rows)
    gnd = z["on_ground"][rows].astype(bool) | ((z["mario_row_bottom"][rows] >= 70) & (z["mario_row_bottom"][rows] <= 74)
                                                & ~z["ascending"][rows].astype(bool))
    s = [f"{n}:{(ch & (x >= a) & (x < b)).sum()}" for n, a, b in ZONES if (ch & (x >= a) & (x < b)).sum()]
    print(f"call {call}: active rows {int((h > 0).sum())}, changed {ch.sum()} "
          f"(noA->A {(ch & ~HA[g0] & HA[g1]).sum()}, A->noA {(ch & HA[g0] & ~HA[g1]).sum()}, "
          f"L->noL {(ch & HL[g0] & ~HL[g1]).sum()}) | " + " ".join(s))
    for p in np.flatnonzero(ch):
        if lst or 1424 <= x[p] < 1545:
            i = rows[p]
            print(f"    ep {tr['episode'][i]:2d} s{tr['step'][i]:4d} x {x[p]:5d} {'gnd' if gnd[p] else 'air'} "
                  f"ft {z['mario_row_bottom'][i]:3d} Ah{int(z['a_held_prev'][i]):+d} d{dc1[p]:5.0f} h {h[p]:5.2f} "
                  f"{short(g0[p])}->{short(g1[p])} aP {a_pref(c['q'][p]):+.2f}")
