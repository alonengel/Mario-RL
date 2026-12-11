import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for call in (0, 1, 2, 3, 4):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    fp = ROOT / "work" / f"feat_{call:03d}.npz"
    if not fp.exists():
        import subprocess, sys
        subprocess.run([sys.executable, str(ROOT / "work" / "feats.py"), str(call)], check=True, capture_output=True)
    f = dict(np.load(fp)); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]
    ep, x = t["episode"], t["x_before"]; N = len(x)
    stuck = np.zeros(N, bool)
    for i in range(1, N): stuck[i] = ep[i] == ep[i - 1] and x[i] == x[i - 1]
    F = f["feat"].reshape(-1, 64, 7, 7)
    rows.append((F[ok, 10, 5, 3], F[ok, 7, 4, 3], x[ok], stuck[ok], np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok], ep[ok], np.full(ok.sum(), call)))
v = np.concatenate([r[0] for r in rows]); v7 = np.concatenate([r[1] for r in rows]); x = np.concatenate([r[2] for r in rows]); st = np.concatenate([r[3] for r in rows])
h = np.concatenate([r[4] for r in rows]); ep = np.concatenate([r[5] for r in rows]); cl = np.concatenate([r[6] for r in rows])
for th in (0.7, 0.75, 0.8):
    for px, nm in ((594, "pipe2"), (722, "pipe3"), (898, "pipe4"), (434, "pipe1")):
        m = st & (x == px)
        air = (x >= px - 40) & (x <= px + 20) & (h >= 3) & (h < 60)
        print(f"th {th} {nm}: stuck frac>th {np.mean(v[m] > th):.2f} | in-air near frac>th {np.mean(v[air] > th):.3f} (n {air.sum()})", end="")
        print(f" | with ch7-veto in-air {np.mean((v[air] - v7[air]) > th):.3f}")
    far = (x < 380) | (x > 950)
    print(f"   elsewhere (x<380 or >950): frac>th {np.mean(v[far] > th):.4f}; x where:", np.unique(x[far & (v > th)] // 50 * 50)[:15])
# per-run check at pipe 2: does a run have both >th and <th states?
print("\nper pipe-2 stuck run (call 3): min/max of ch10 r5c3")
for e in np.unique(ep[(cl == 3) & st & (x == 594)]):
    m = (cl == 3) & st & (x == 594) & (ep == e)
    print(f"  ep{e:2d}: n {m.sum():3d} min {v[m].min():.2f} median {np.median(v[m]):.2f} max {v[m].max():.2f}")
