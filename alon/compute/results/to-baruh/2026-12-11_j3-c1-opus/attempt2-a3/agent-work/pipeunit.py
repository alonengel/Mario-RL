import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, xs, hs, dqs, acts, eps, cs = [], [], [], [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]; q = t["q"].astype(float)
    Fs.append(f["feat"][ok]); xs.append(t["x_before"][ok]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok])
    dqs.append((q[:, 1] - q[:, 0])[ok]); acts.append(t["action"][ok]); eps.append(t["episode"][ok]); cs.append(np.full(ok.sum(), call))
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(xs); h = np.concatenate(hs); dq = np.concatenate(dqs); a = np.concatenate(acts)
pipes = [448, 608, 736, 912, 2608, 2864]
d = np.array([min([p - 16 - v for p in pipes if p - 16 - v >= -2] or [9999]) for v in x])
P = np.maximum(0, F_[:, 9, 5, 6] + F_[:, 7, 5, 6] + F_[:, 63, 6, 5] - 0.15)
print("per-distance P distribution (all states): min / median / max ; on-ground J-rate now -> after (dq - 3P)")
for b0 in range(28, 112, 7):
    m = (d >= b0) & (d < b0 + 7)
    g = m & (h <= 3)
    print(f"  d {b0:3d}-{b0 + 6:3d}: P {P[m].min():.2f} / {np.median(P[m]):.2f} / {P[m].max():.2f}  | J {a[g].mean():.2f} -> {np.mean(dq[g] - 3 * P[g] > 0):.2f} (n {g.sum()})")
off = d > 110
print(f"far from pipes: n={off.sum()}, P>0 in {np.mean(P[off] > 0):.4f}, P>0.3 in {np.mean(P[off] > 0.3):.4f}; x where P>0.3:", np.unique(x[off & (P > 0.3)] // 50 * 50))
