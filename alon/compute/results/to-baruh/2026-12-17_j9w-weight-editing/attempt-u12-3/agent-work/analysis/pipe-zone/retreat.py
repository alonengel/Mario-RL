"""At the pipe-3/4 base in the low-Q regime: what decides R+A (stay, A-trap) vs L+A+B (retreat)?
Frames: x within 3 of block 722 or 898, Qmax < 5, policy decisions. Compares per-unit contributions to
Q[R+A] - Q[L+A+B] between frames where the net chose an R-action and frames where it chose an L-action.
Also: escape statistics at the base (how A was released, by whom) and margins needed to stop retreats.
python work/analysis/pipe-zone/retreat.py"""
import numpy as np

from jumps import standing
from pz import HAS_A, HAS_L, HAS_R, HERE, NAMES, ROOT, SHORT, load_trace, load_weights

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W9, b9 = w["9.weight"], w["9.bias"]
mp = np.load(HERE / "mario_pos.npz")
H = t["hidden"].astype(np.float32)
Q, X, A, R, E = t["q"], t["x_before"], t["action"], t["random"], t["episode"]
base = np.isin(X, [719, 720, 721, 722, 895, 896, 897, 898]) & (Q.max(1) < 5) & ~R
idx = np.flatnonzero(base)
am = Q[idx].argmax(1)
print(f"low-Q policy decisions at the pipe-3/4 base: {len(idx)}; argmax counts:",
      {NAMES[a]: int((am == a).sum()) for a in range(12) if (am == a).any()})
for e in np.unique(E[idx]):
    s = idx[E[idx] == e]
    a = Q[s].argmax(1)
    print(f"  ep {e:2d}: n={len(s):3d}  " + " ".join(f"{SHORT[k]}:{int((a == k).sum())}" for k in range(12) if (a == k).any()))
isR = HAS_R[am]
isL = HAS_L[am]
cRL = W9[2] - W9[9]
d = Q[idx, 2] - Q[idx, 9]
print(f"\nQ[R+A]-Q[L+A+B]: R-chosen frames median {np.median(d[isR]):+.2f} (n={isR.sum()}), L-chosen median {np.median(d[isL]):+.2f} (n={isL.sum()})")
con = H[idx] * cRL
diff = con[isR].mean(0) - con[isL].mean(0)
o = np.argsort(-np.abs(diff))[:12]
print("units separating R-chosen from L-chosen (mean contribution to Q[R+A]-Q[L+A+B], R-frames minus L-frames):")
print("   " + "  ".join(f"u{u}:{diff[u]:+.2f} (h {H[idx][isR, u].mean():.1f} vs {H[idx][isL, u].mean():.1f})" for u in o))
print("margin by which the best L-action beats the best non-L action when an L-action is chosen: ",
      np.percentile(Q[idx][isL][:, [6, 7, 8, 9]].max(1) - np.delete(Q[idx][isL], [6, 7, 8, 9], axis=1).max(1), [50, 90, 100]).round(2))

# Mario's top row / standing at these frames
tops = mp["top"][idx]
print("\nMario top row at those frames: median", np.nanmedian(tops), " fraction standing (>=65):", np.nanmean(tops >= 65).round(2))

# Escapes from the base: for every stall at the P3/P4 base (>= 3 decisions at x within 3 of block), list how it ended
print("\nStalls at the P3/P4 base (>= 3 consecutive decisions with x within 3 of the block):")
for e in range(30):
    rows = np.flatnonzero(E == e)
    x = X[rows]
    n = len(rows)
    p = 0
    while p < n:
        xb = next((b for b in (722, 898) if b - 3 <= x[p] <= b), None)
        if xb is None:
            p += 1
            continue
        q = p
        while q < n and xb - 3 <= x[q] <= xb:
            q += 1
        if q - p >= 3:
            nxt = "episode end (" + res["episodes"][e]["end"] + ")" if q >= n else ("cleared" if x[q] > xb else f"left to x {x[q]}")
            # how many decisions holding A standing, releases by net/random, fresh presses
            acts = A[rows[p:q]]
            rnd = R[rows[p:q]]
            rel_net = sum(1 for k in range(p + 1, q) if HAS_A[A[rows[k - 1]]] and not HAS_A[A[rows[k]]] and not R[rows[k]])
            rel_rnd = sum(1 for k in range(p + 1, q) if HAS_A[A[rows[k - 1]]] and not HAS_A[A[rows[k]]] and R[rows[k]])
            nL = int(sum(HAS_L[a] and not r for a, r in zip(acts, rnd)))
            print(f"  ep {e:2d} pipe@{xb} pos {p}-{q - 1} ({q - p} dec): A-actions {int(HAS_A[acts].sum())}, L-actions(policy) {nL}, "
                  f"A releases by net {rel_net} / random {rel_rnd} -> {nxt}")
        p = q
