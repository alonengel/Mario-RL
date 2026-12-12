"""Lenient Koopa search: features with high mean when the Koopa is at screen columns a..b; list where else they fire."""
import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]; a0 = int(sys.argv[2]); b0 = int(sys.argv[3])
def koopa_col(p):
    p = p.astype(int); b = p[65:72] >= 155; cnt = b.sum(0)
    for c in range(2, 82):
        if cnt[c] >= 5 and cnt[c-2] <= 1 and cnt[c+2] <= 1 and (p[60:64, c-1:c+2] == 137).all(): return c
    return -1
Xs, cs, xs, vs, es = [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    col = np.array([koopa_col(p) for p in t["picture"]], float)
    col[~((t["x_before"] >= 1540) & (t["x_before"] <= 1690))] = -1
    Xs.append(f["feats"].astype(np.float32)); cs.append(col); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call)
X = np.concatenate(Xs); col = np.concatenate(cs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es)
N = len(xb); static = np.zeros(N, bool)
for i in range(2, N):
    if ep[i-2] == ep[i] and xb[i] == xb[i-1] == xb[i-2]: static[i] = True
inb = valid & (col >= a0) & (col <= b0)
none = valid & ((xb < 1520) | (xb > 1720))
print("frames with koopa at cols", a0, "-", b0, ":", inb.sum(), "| x range", xb[inb].min(), xb[inb].max())
frac_in = (X[inb] > 0.1).mean(0); frac_out = (X[none] > 0.1).mean(0)
score = frac_in - 20 * frac_out
for i in np.argsort(-score)[:14]:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    a = X[:, i]; m = none & (a > 0.1)
    prof = " ".join(f"{a[valid & (col >= s) & (col < s + 4)].mean():.2f}" if (valid & (col >= s) & (col < s + 4)).sum() > 3 else " nan" for s in range(44, 84, 4))
    print(f"ch{c}[{r},{k}] active in bin {frac_in[i]:.2f} (mean {a[inb].mean():.2f}) | elsewhere {frac_out[i]:.4f} static {int((m & static).sum())} at x {np.unique((xb[m] // 100) * 100).tolist()[:14]} | mean by koopa col 44..80 step 4: {prof}")
