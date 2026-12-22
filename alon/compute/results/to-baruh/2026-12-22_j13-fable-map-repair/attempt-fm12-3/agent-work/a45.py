"""Static false alarms of the FALL7 features (Mario standing still 4 frames, any column): per-feature contribution and commonest maps."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool3.npz"); c3, rows, mc, gr = z["c3"], z["rows"], z["mc"], z["gr"]
Ds, Ps = [], []
for call in (0, 1, 2):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    Ds.append({k: v[keep] for k, v in d.items()}); Ps.append(s[keep])
d = {k: np.concatenate([x[k] for x in Ds]) for k in Ds[0]}
S = np.concatenate(Ps)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
static = ok & (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 1] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
print("fully static stacks (all 4 maps identical):", int(static.sum()))
F = {"11@53": (11, 5, 3), "42@54": (42, 5, 4), "47@53": (47, 5, 3), "12@43": (12, 4, 3), "63@34": (63, 3, 4), "44@64": (44, 6, 4),
     "63@04": (63, 0, 4), "63@14": (63, 1, 4), "63@24": (63, 2, 4), "20@04": (20, 0, 4), "20@14": (20, 1, 4), "20@24": (20, 2, 4), "20@34": (20, 3, 4)}
print("feature: P(>0.3 | static stack), mean | by Mario col 5,6,7,8 P(>0.3)")
for n, (k, R, C) in F.items():
    v = c3[:, k, R, C]
    print(f"  {n}: {np.mean(v[static] > 0.3):.3f} mean {v[static].mean():.3f} | " + " ".join(f"c{c}:{np.mean(v[static & (mc == c)] > 0.3):.2f}" for c in (5, 6, 7, 8)))
FALL7 = sum(c3[:, k, R, C] for k, R, C in [(11, 5, 3), (42, 5, 4), (47, 5, 3), (12, 4, 3), (63, 3, 4), (44, 6, 4)])
m = static & (FALL7 > 1)
print("\nstatic stacks with FALL7 > 1:", int(m.sum()), "of", int(static.sum()), "| by Mario col:", np.bincount(mc[m], minlength=12))
keys = {}
for i in np.flatnonzero(m):
    keys.setdefault(S[i, 3].tobytes(), []).append(i)
for idxs in sorted(keys.values(), key=len, reverse=True)[:8]:
    i = idxs[0]
    print(f"\n x{len(idxs)} FALL7 {FALL7[i]:.2f} | " + " ".join(f"{n}={c3[i, k, R, C]:.2f}" for n, (k, R, C) in list(F.items())[:6]))
    print(show(S[i, 3]))
