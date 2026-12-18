"""Offline check of an edited network on recorded states: which greedy decisions would change (analysis only)."""
import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
def qvals(w, feats):
    h = np.maximum(feats.astype(np.float32) @ w["7.weight"].T + w["7.bias"], 0)
    return h @ w["9.weight"].T + w["9.bias"], h
def compare(call, w, verbose=True):
    T = Trace(call)
    feats = np.load(f"work/feats_{int(call):03d}.npy")
    wcall = dict(np.load(f"log/calls/{int(call):03d}/weights.npz"))
    full = T.full
    q0, h0 = qvals(wcall, feats[full]); q1, h1 = qvals(w, feats[full])
    a0 = q0.argmax(1); a1 = q1.argmax(1)
    V = q0.max(1)
    out = {"T": T, "full": np.flatnonzero(full), "q0": q0, "q1": q1, "a0": a0, "a1": a1, "h1": h1, "V": V}
    if verbose:
        print("rows", len(a0), "changed", int((a0 != a1).sum()))
        for lo, hi in [(-100, 6), (6, 20), (20, 40), (40, 70), (70, 300)]:
            m = (V >= lo) & (V < hi)
            ch = m & (a0 != a1)
            print(f" V[{lo},{hi}) n={m.sum():5d} changed {ch.sum():5d} ({ch.sum()/max(m.sum(),1):.2f})  new action hist {np.bincount(a1[m], minlength=12)}  old {np.bincount(a0[m], minlength=12)}")
    return out
