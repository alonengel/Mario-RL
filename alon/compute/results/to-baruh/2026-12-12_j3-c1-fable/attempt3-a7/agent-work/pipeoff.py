import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
cand = sys.argv[1]; units = [int(u) for u in sys.argv[2].split(",")]; calls = [int(c) for c in sys.argv[3].split(",")]
w = dict(np.load(cand)); PIPES = [448, 608, 736, 912]
Hs, xs, vs, es, dos, dns = [], [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    X = f["feats"].astype(np.float32)
    H = np.maximum(X @ w["7.weight"].T + w["7.bias"], 0); Q = H @ w["9.weight"].T + w["9.bias"]
    Hs.append(H[:, units]); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call); dos.append(t["q"][:, 1] - t["q"][:, 0]); dns.append(Q[:, 1] - Q[:, 0])
H = np.concatenate(Hs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es); d_old = np.concatenate(dos); d_new = np.concatenate(dns)
N = len(xb); static = np.zeros(N, bool)
for i in range(2, N):
    if ep[i-2] == ep[i] and xb[i] == xb[i-1] == xb[i-2]: static[i] = True
for j, u in enumerate(units):
    a = H[:, j]
    out = valid & ((xb < 440) | (xb > 930))
    print(f"unit {u}: active {np.mean(a[valid] > 0):.3f}; outside pipe zone {np.mean(a[out] > 0):.4f} max {a[out].max():.2f} x bins {np.unique((xb[out & (a > 0)] // 50) * 50).tolist()}; static frames active {np.mean(a[static & valid] > 0):.4f} (n={int((a[static & valid] > 0).sum())}) max {a[static & valid].max():.2f}")
for jp, P in enumerate(PIPES[1:], start=2):
    print(f"== pipe {jp} (x={P}): dx | n | units mean(min,max) | old d mean | new d mean(min)")
    for dx0 in range(105, 6, -7):
        m = valid & (P - xb >= dx0) & (P - xb < dx0 + 7) & ~static
        if m.sum() < 3: continue
        print(f"  dx {dx0:3d}-{dx0+6:3d} n {m.sum():3d} | " + " ".join(f"{H[m, j].mean():5.2f}({H[m, j].min():4.2f},{H[m, j].max():4.2f})" for j in range(len(units))) + f" | old {d_old[m].mean():+6.2f} | new {d_new[m].mean():+6.2f} ({d_new[m].min():+6.2f})")
    m = valid & static & (np.abs(P - 14 - xb) < 4)
    print(f"  stuck (static, dx~14) n {m.sum()} | " + " ".join(f"{H[m, j].mean():5.2f}(max {H[m, j].max():4.2f})" for j in range(len(units))) + f" | old {d_old[m].mean():+6.2f} new {d_new[m].mean():+6.2f}")
chg = valid & ((d_new > 0) != (d_old > 0))
print("decisions changed:", chg.sum(), {int(k): int(n) for k, n in zip(*np.unique((xb[chg] // 50) * 50, return_counts=True))})
