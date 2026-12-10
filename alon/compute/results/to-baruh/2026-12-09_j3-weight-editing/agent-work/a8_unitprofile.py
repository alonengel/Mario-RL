"""Where along the level each important hidden unit is active (baseline trace). Statistics only."""
import numpy as np

np.set_printoptions(linewidth=250, precision=1, suppress=True)
w = dict(np.load("base.npz"))
d = w["9.weight"][1] - w["9.weight"][0]
t = np.load("log/calls/000/trace.npz")
H = t["hidden"].astype(np.float32)
x = t["x_before"]
C = H * d
print("rows", len(x))
tot = np.abs(C).mean(axis=0)
order = np.argsort(-tot)
print("share of mean |contribution| by the top 10/20/40 units: %.2f %.2f %.2f" % tuple(tot[order[:k]].sum() / tot.sum() for k in (10, 20, 40)))
bins = np.arange(0, 2101, 100)
idx = np.digitize(x, bins) - 1
print("decisions per 100-px bin:", np.bincount(idx, minlength=len(bins) - 1)[:21])
print("unit   d     frac>0.1  mean contribution to Q1-Q0 per x bin (0-100, 100-200, ...)")
for h in order[:40]:
    prof = [C[idx == b, h].mean() if (idx == b).any() else 0 for b in range(21)]
    print(f"{h:4d} {d[h]:+5.2f}  {np.mean(H[:, h] > 0.1):.2f}   " + " ".join(f"{v:+5.1f}" for v in prof))
# units that are always on (bias-like)
on = (H > 0.05).mean(axis=0)
print("units active in >95% of decisions:", int((on > 0.95).sum()), " never active (<0.1%):", int((on < 0.001).sum()))
dead = np.flatnonzero(on < 0.001)
print("never-active units:", dead.tolist())
print("their d:", np.round(d[dead], 2))
alw = np.flatnonzero(on > 0.95)
print("sum over always-on units of mean contribution: %.3f" % C[:, alw].mean(axis=0).sum())
