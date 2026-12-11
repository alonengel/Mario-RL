"""Which hidden units drive J in the last decision before touchdown (A then held at landing)?"""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, labs, acts, dqs, xs = [], [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    ep = t["episode"]; b = p["bottom"]; h = np.where(b >= 0, 72 - b, 99); N = len(ep)
    L = np.zeros(N, bool)
    for i in range(1, N - 1):
        if ep[i + 1] == ep[i] == ep[i - 1] and 3 < h[i] < 20 and h[i + 1] <= 2 and h[i - 1] > h[i] and not t["random"][i]:
            L[i] = True
    q = t["q"].astype(float)
    Hs.append(t["hidden"][L].astype(float)); acts.append(t["action"][L]); dqs.append((q[:, 1] - q[:, 0])[L]); xs.append(t["x_before"][L])
H = np.concatenate(Hs); a = np.concatenate(acts); dq = np.concatenate(dqs); x = np.concatenate(xs)
print(f"pre-landing decisions: {len(a)}, J pressed in {a.mean():.2f}; dq median {np.median(dq):+.2f}")
C = H * d
J, Z = a == 1, a == 0
diff = C[J].mean(0) - C[Z].mean(0)
for u in np.argsort(-diff)[:10]:
    print(f"  u{u:3d} d={d[u]:+.2f} contrib J {C[J, u].mean():+.2f} vs 0 {C[Z, u].mean():+.2f} (act {H[J, u].mean():.2f} vs {H[Z, u].mean():.2f})")
print("x distribution of J-pressed pre-landing:", np.histogram(x[J], bins=[0, 500, 1000, 1500, 2000, 3200])[0])
