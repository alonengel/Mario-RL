import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=250, suppress=True, precision=2)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = load_trace(call)
s = np.load(f"work/s{call:03d}.npy")
ep, x, st = t["episode"], t["x_before"], t["step"]
code = t["hidden"][:, :32].astype(np.float64)
ds = np.zeros(len(s)); same = ep[1:] == ep[:-1]
ds[1:] = np.where(same, s[1:] - s[:-1], 0)
# need 3 previous decisions in the trace so that the 4-picture stack is all inside the episode
k = np.zeros(len(s), int)
for i in range(len(s)):
    k[i] = k[i - 1] + 1 if i and ep[i] == ep[i - 1] else 0
run = (k >= 3) & (ds > 9)
for j in (1, 2, 3):
    run[j:] &= ds[:-j][: len(run) - j] > 9  # moving fast during the whole stack
static = (k >= 4) & (ds == 0)
for j in (1, 2, 3):
    static[j:] &= ds[:-j][: len(static) - j] == 0
print("running frames", run.sum(), "static frames", static.sum())
R = np.flatnonzero(run)
D = np.linalg.norm(code[R][:, None] - code[R][None], axis=2)
dS = np.abs(s[R][:, None] - s[R][None])
diff_ep = ep[R][:, None] != ep[R][None]
print("code distance between running frames of DIFFERENT episodes, by |delta s|:")
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9), (9, 12), (12, 18), (18, 24), (24, 36), (36, 48), (48, 72), (72, 120), (120, 250), (250, 500), (500, 2000)):
    sel = diff_ep & (dS >= lo) & (dS < hi)
    if sel.sum():
        v = D[sel]
        print(f"  ds {lo:4d}-{hi:4d}: n {sel.sum():6d}  p5 {np.percentile(v,5):5.2f}  median {np.median(v):5.2f}  p95 {np.percentile(v,95):5.2f}  min {v.min():5.2f}")
print("norm of running codes: median", np.median(np.linalg.norm(code[R], axis=1)))
# static codes vs running codes: at which running s is the code closest to a static code at s0?
S = np.flatnonzero(static)
print("static frame (s) -> nearest running frame of another episode: its s offset and distance")
seen = set()
for i in S:
    key = (ep[i], round(s[i]))
    if key in seen: continue
    seen.add(key)
    oth = R[ep[R] != ep[i]]
    d = np.linalg.norm(code[oth] - code[i], axis=1)
    j = oth[d.argmin()]
    print(f"  ep {ep[i]:2d} x {x[i]:4d} s {s[i]:6.1f}: nearest running s {s[j]:6.1f} (offset {s[j]-s[i]:+5.1f}) dist {d.min():.2f}")
