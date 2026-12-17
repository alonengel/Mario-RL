"""Step 3b: do hidden units encode Mario's height or vertical velocity? HIGH regime (Qmax>20) and LOW regime.
For each alive unit: AUC AIR(UP+DOWN) > GROUND, AUC DOWN > UP, mean activation by vertical-velocity bins
(dc = centre row change between the two newest pictures; + = moving down) and by height (feet row) bins in the air.
Then threshold tables for hand-picked candidates and simple sums. Writes units_motion.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import ROOT, load_trace  # noqa: E402
from units_phase import auc  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
alive = np.load(ROOT / "work" / "alive_units.npy")
ph, valid, land, f, c = lab["phase"], lab["valid"], lab["land"], lab["f"], lab["c"]
h = t["hidden"].astype(np.float32)
qmax = t["q"].max(1)
ep = t["episode"]
prv = np.r_[False, ep[1:] == ep[:-1]]
dc = np.where(prv, c - np.r_[0, c[:-1]], 0)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


for rname, base in (("HIGH (Qmax>20)", valid & (qmax > 20)), ("LOW (Qmax<=20)", valid & (qmax <= 20))):
    G, U, D = base & (ph == 0), base & (ph == 1), base & (ph == 2)
    A = U | D
    P(f"=== {rname}")
    stats = []
    for u in alive:
        hu = h[:, u]
        a_air = auc(hu[A], hu[G])
        a_du = auc(hu[D], hu[U])
        # correlation of activation with dc and with height among airborne rows (plain Pearson, descriptive)
        x1, x2, y = dc[A], f[A].astype(float), hu[A]
        r_v = np.corrcoef(x1, y)[0, 1] if y.std() > 0 else np.nan
        r_h = np.corrcoef(x2, y)[0, 1] if y.std() > 0 else np.nan
        stats.append((u, a_air, a_du, r_v, r_h, np.mean(hu[A] > 0)))
    P(" top AIR>GROUND units: unit AUC(air>ground) AUC(down>up) r(act,dc|air) r(act,feet|air) fire|air")
    for s in sorted(stats, key=lambda s: -s[1])[:8]:
        P("  %4d  %.2f  %.2f  %+.2f  %+.2f  %.2f" % s)
    P(" top GROUND>AIR units:")
    for s in sorted(stats, key=lambda s: s[1])[:6]:
        P("  %4d  %.2f  %.2f  %+.2f  %+.2f  %.2f" % s)
    P(" strongest |r(act, dc)| among airborne rows (velocity coding; + = more active when moving down):")
    for s in sorted([s for s in stats if not np.isnan(s[3])], key=lambda s: -abs(s[3]))[:8]:
        P("  %4d  %.2f  %.2f  %+.2f  %+.2f  %.2f" % s)
    P(" strongest |r(act, feet row)| among airborne rows (height coding; + = more active when LOWER):")
    for s in sorted([s for s in stats if not np.isnan(s[4])], key=lambda s: -abs(s[4]))[:8]:
        P("  %4d  %.2f  %.2f  %+.2f  %+.2f  %.2f" % s)
    P()

# threshold tables in the HIGH regime for candidates and sums (hand-picked from the tables above)
base = valid & (qmax > 20)
G, U, D, Lnd = base & (ph == 0), base & (ph == 1), base & (ph == 2), base & land
P("=== HIGH regime threshold tables: fraction of rows with score > threshold (DOWN / LAND / UP / GROUND)")
cands = {"h89": h[:, 89], "h448": h[:, 448], "h370": h[:, 370], "h159": h[:, 159],
         "h89+h159": h[:, 89] + h[:, 159], "h89-h448": h[:, 89] - h[:, 448]}
for name, s in cands.items():
    qs = np.percentile(s[D], [25, 50, 75])
    for th in sorted(set([0.0] + [round(float(v), 2) for v in qs])):
        P(f"  {name:10s} > {th:6.2f}:  DOWN {np.mean(s[D] > th):.2f}  LAND {np.mean(s[Lnd] > th):.2f}  "
          f"UP {np.mean(s[U] > th):.2f}  GROUND {np.mean(s[G] > th):.2f}")
(OUT / "units_motion.txt").write_text("\n".join(lines), encoding="utf-8")
