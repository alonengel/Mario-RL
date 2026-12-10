"""Offline check of an edited network on the decisions recorded in earlier scoring calls (no game).

For each recorded decision the input is rebuilt (work/feat_CALL.npz holds the frozen conv features),
the edited Linear 7 / Linear 9 are applied, and the new Q1-Q0 is compared with the base network's.
usage: offline.py NET.npz CALL [X0 X1 ep,ep,...]   -> summary, and optionally a listing of a window
"""
import sys

import numpy as np


def dq_of(w, F):
    h = np.maximum(F @ w["7.weight"].T + w["7.bias"], 0)
    q = h @ w["9.weight"].T + w["9.bias"]
    return q[:, 1] - q[:, 0], h


if __name__ == "__main__":
    net, call = sys.argv[1], int(sys.argv[2])
    base, new = dict(np.load("base.npz")), dict(np.load(net))
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    z = np.load(f"work/feat_{call:03d}.npz")
    F, valid = z["feat"].astype(np.float32), z["valid"]
    x, ep = t["x_before"], t["episode"]
    d0, _ = dq_of(base, F)
    d1, _ = dq_of(new, F)
    ch = valid & ((d0 > 0) != (d1 > 0))
    print(f"{net} on call {call}: {int(valid.sum())} decisions, greedy action changes in {int(ch.sum())}")
    print("  changes per 100-px bin of x:", {int(b * 100): int(c) for b, c in enumerate(np.bincount(x[ch] // 100)) if c})
    print("  to jump:", int((ch & (d1 > 0)).sum()), " to no-jump:", int((ch & (d1 <= 0)).sum()),
          " | max |change of Q1-Q0| %.2f" % np.abs(d1 - d0)[valid].max())
    if len(sys.argv) > 5:
        x0, x1 = int(sys.argv[3]), int(sys.argv[4])
        L = np.load(f"work/lab_{call:03d}.npz")
        for e in [int(v) for v in sys.argv[5].split(",")]:
            m = np.flatnonzero(valid & (ep == e) & (x >= x0) & (x <= x1))
            print(f"  ep {e}:   x  state  recorded action | base Q1-Q0 -> edited")
            for i in m:
                print(f"      {x[i]:5d}   {L['state'][i]}      {'J' if t['action'][i] else '.'}{'r' if t['random'][i] else ' '}        | {d0[i]:+6.2f} -> {d1[i]:+6.2f}")
