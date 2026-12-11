import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]; ep = t["episode"]; x = t["x_before"]
    N = len(x); stuck = np.zeros(N, bool)
    for i in range(1, N): stuck[i] = ep[i] == ep[i - 1] and x[i] == x[i - 1]
    F = f["feat"].reshape(-1, 64, 7, 7)
    rows.append((F[ok, 8, 5, 4], x[ok], stuck[ok], np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok], t["action"][ok]))
v = np.concatenate([r[0] for r in rows]); x = np.concatenate([r[1] for r in rows]); st = np.concatenate([r[2] for r in rows]); h = np.concatenate([r[3] for r in rows]); a = np.concatenate([r[4] for r in rows])
for px in (434, 594, 722, 898):
    m = st & (x == px)
    if m.sum() == 0: continue
    print(f"stuck at {px}: n={m.sum()} ch8r5c4 percentiles 10/50/90/max: {np.percentile(v[m], [10, 50, 90, 100]).round(2)}  frac>0.68: {np.mean(v[m] > 0.68):.2f}")
    near = ~st & (x >= px - 60) & (x <= px + 5)
    print(f"   not stuck, x in [{px - 60},{px + 5}]: n={near.sum()} frac>0.68 {np.mean(v[near] > 0.68):.3f}; of those, heights: {np.unique(h[near & (v > 0.68)])[:15]}")
other = ~np.isin(x, [434, 594, 722, 898]) & ~((x > 380) & (x < 920))
print(f"elsewhere (x outside 380-920): n={other.sum()} frac>0.68 {np.mean(v[other] > 0.68):.4f}  x where: {np.unique(x[other & (v > 0.68)] // 50 * 50)}")
print()
for px in (594, 722, 898):
    m = st & (x == px)
    g = m & (h <= 2); air = m & (h >= 5) & (h < 60)
    for thr in (0.68, 0.9, 1.1):
        print(f"pipe-stuck {px} thr {thr}: standing n={g.sum()} frac>thr {np.mean(v[g] > thr):.2f} | in-air n={air.sum()} frac>thr {np.mean(v[air] > thr):.2f}")
