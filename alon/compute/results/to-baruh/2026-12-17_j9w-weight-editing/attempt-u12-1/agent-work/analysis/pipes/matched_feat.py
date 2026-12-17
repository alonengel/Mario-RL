"""Conv-feature contrast for the matched sets of matched_vel.py (low rising take-off+1..3 vs low falling, in front of
tall pipes), plus 'just landed' vs 'standing 2+ decisions' on the ground in the same zones.
Usage: python matched_feat.py CALL
Prints the features with the largest effect size and how cleanly they separate (overlap of ranges), and Mario's
screen column statistics in both sets."""
import sys
import numpy as np
from common import load, base, features, obs_for, valid_rows, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
xb = tr["x_before"]
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
ks = K["ksince"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
rb = z["mario_row_bottom"]
vr = np.zeros(len(xb), bool)
vr[valid_rows(tr)] = True
zone = ((xb >= 650) & (xb <= 716)) | ((xb >= 826) & (xb <= 892))
low = (rb >= 55) & (rb <= 71)
sets = {
    "rise": vr & zone & low & (ks >= 1) & (ks <= 3) & (dy < 0),
    "fall": vr & zone & low & ~og & (dy >= 2),
    "landed": vr & zone & z["landing"].astype(bool),
    "stand2": vr & zone & og & ~z["landing"].astype(bool) & (np.abs(dy) <= 1) & (z["qmax"] >= 5),
}
F = {}
for k, m in sets.items():
    idx = np.flatnonzero(m)
    F[k] = features(w, obs_for(tr, idx)).astype(np.float64)
    print(f"{k}: {len(idx)} rows, mario col pred mean {z['mario_col_pred'][idx].mean():.1f} (sd {z['mario_col_pred'][idx].std():.1f})")


def contrast(a, b, title, n=15):
    A, B = F[a], F[b]
    sp = np.sqrt((A.var(0) + B.var(0)) / 2) + 1e-6
    d = (A.mean(0) - B.mean(0)) / sp
    o = np.argsort(-np.abs(d))
    print(f"\n{title}: top features (ch, row, col): d | {a} mean [min,max] | {b} mean [min,max]")
    for f in o[:n]:
        c, r, col = f // 49, (f % 49) // 7, f % 7
        print(f"  {f:4d} ch{c:2d} ({r},{col}) d {d[f]:+.2f} | {A[:, f].mean():.2f} [{A[:, f].min():.2f},{A[:, f].max():.2f}] | "
              f"{B[:, f].mean():.2f} [{B[:, f].min():.2f},{B[:, f].max():.2f}]")


contrast("rise", "fall", "low rising vs low falling")
contrast("landed", "stand2", "just landed vs standing 2+ decisions")
