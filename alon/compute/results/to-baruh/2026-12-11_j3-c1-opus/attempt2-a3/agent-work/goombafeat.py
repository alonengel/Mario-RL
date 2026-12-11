"""Which conv channels/positions respond to a ground Goomba ahead? (statistics over recorded states of calls 0 and 1)"""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, gs, hs, xs = [], [], [], []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz")) if (ROOT / "work" / f"goomba_{call:03d}.npz").exists() else None
    if gp is None:
        import subprocess, sys
        subprocess.run([sys.executable, str(ROOT / "work" / "goomba_pos.py"), str(call)], check=True)
        gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    ok = f["ok"]
    Fs.append(f["feat"][ok]); gs.append(gp["gcol"][ok]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok]); xs.append(t["x_before"][ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
pits = [(1104, 1136), (1376, 1424)]
nearpit = np.zeros(len(x), bool)
for p0, p1 in pits:
    nearpit |= (x > p0 - 130) & (x < p1 + 20)
base = ~nearpit
groups = {"g10-30": base & (gd >= 10) & (gd < 30), "g30-50": base & (gd >= 30) & (gd < 50), "g50-80": base & (gd >= 50) & (gd < 80),
          "g80-120": base & (gd >= 80) & (gd < 120), "none": base & (gd > 200)}
for k, m in groups.items():
    print(k, m.sum())
M0 = F_[groups["none"]].mean(0); S0 = F_[groups["none"]].std(0) + 0.05
np.set_printoptions(precision=2, suppress=True)
for name in ("g10-30", "g30-50", "g50-80"):
    Mg = F_[groups[name]].mean(0)
    z = (Mg - M0) / S0
    order = np.argsort(-z[:, 3:, :].reshape(-1))[:8]
    print(f"\n{name}: top channels (rows 3-6) by z-score vs none")
    for kk in order:
        c, rr, cc = np.unravel_index(kk, (64, 4, 7)); rr += 3
        vals = " ".join(f"{F_[groups[g], c, rr, cc].mean():.2f}" for g in groups)
        print(f"  ch{c:2d} r{rr} c{cc}: z={z[c, rr, cc]:+.1f} | means over groups {list(groups)}: {vals}")
