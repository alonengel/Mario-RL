"""Pre-activation of unit 322 (feat @ W7[322] + b7[322], float16 cached features) at the pipe-2-top cut rows and its
distribution by x band in the running regime (calls 000+001): could a bias shift extend u322 to x 620-660?"""
import numpy as np

from p3c import HERE, ROOT, load_trace, weights

w = weights(1)
U = 322
Z, X, QM, KEY = [], [], [], {}
for call in (0, 1):
    t, _ = load_trace(call)
    z = np.load(ROOT / f"work/cache/feat_{call:03d}.npz")
    rows, f = z["rows"], z["feat"].astype(np.float32)
    pre = f @ w["7.weight"][U] + w["7.bias"][U]
    Z.append(pre)
    X.append(t["x_before"][rows])
    QM.append(t["q"][rows].max(1))
    for k, r in enumerate(rows):
        KEY[(call, int(t["episode"][r]), int(r - np.flatnonzero(t["episode"] == t["episode"][r])[0]))] = float(pre[k])
Z, X, QM = map(np.concatenate, (Z, X, QM))
print("u322 pre-activation at the pipe-2-top cut rows (call 001):")
for e, p in ((0, 57), (0, 58), (19, 58), (19, 59), (19, 60), (17, 68), (17, 69), (27, 50), (14, 60), (14, 61), (1, 61), (13, 58), (23, 70)):
    print(f"  ep {e} pos {p}: {KEY[(1, e, p)]:.2f}")
run = QM > 20
for lo, hi in ((0, 200), (200, 400), (400, 560), (560, 600), (600, 640), (640, 680), (680, 720), (720, 900), (900, 3200)):
    m = run & (X >= lo) & (X < hi)
    if m.any():
        print(f"x {lo}-{hi}: n {m.sum():5d}  pre p10/p50/p90 {np.percentile(Z[m], [10, 50, 90]).round(2)}  frac > -3: {(Z[m] > -3).mean():.2f}  frac > 0: {(Z[m] > 0).mean():.2f}")
