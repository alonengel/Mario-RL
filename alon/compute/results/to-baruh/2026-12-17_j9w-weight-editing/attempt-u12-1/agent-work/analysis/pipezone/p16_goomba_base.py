"""Do any live hidden units track a Goomba approaching from behind while Mario waits at a tall-pipe base?
Rows: both calls, on the ground at x 720..723 or 896..899, q < 10 (stuck/base mode). For each row: the nearest detected
ground object behind Mario (rel x in [-90, 0], bottom row >= 66) or none. Per unit: mean activation with no object
behind vs. by distance bin, and the Spearman correlation with the distance (rows with an object).
Hidden activations: the network that played (call 0 base, call 1 try1), so they are the recorded ones.
Usage: python p16_goomba_base.py"""
import numpy as np
from pzc import load, HERE

BINS = [(-90, -60), (-60, -40), (-40, -25), (-25, -10), (-10, 1)]
allH, alld, allc, allx = [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
    byrow = {}
    for j, r in enumerate(o["row"]):
        byrow.setdefault(int(r), []).append(j)
    xb = tr["x_before"]
    m = np.flatnonzero(z["on_ground"].astype(bool) & (((xb >= 720) & (xb <= 723)) | ((xb >= 896) & (xb <= 899)))
                       & (z["qmax"] < 10) & (z["mario_row_bottom"] >= 70))
    for i in m:
        d = [o["lx"][j] - xb[i] for j in byrow.get(int(i), []) if o["bottom"][j] >= 66 and o["npx"][j] >= 4 and -90 <= o["lx"][j] - xb[i] <= 0]
        allH.append(tr["hidden"][i].astype(np.float32))
        alld.append(max(d) if d else np.nan)
        allc.append(call)
        allx.append(xb[i])
H = np.array(allH)
d = np.array(alld)
allx = np.array(allx)
live = np.flatnonzero(H.max(0) > 1)
has = ~np.isnan(d)
print(f"rows {len(d)} (pipe-3 base {np.sum(allx < 800)}, pipe-4 base {np.sum(allx > 800)}); with an object behind: {has.sum()}")
for lab, sel in (("pipe3", allx < 800), ("pipe4", allx > 800)):
    print(f"\n=== {lab} base: units with the largest |Spearman| vs distance behind ===")
    s = sel & has
    if s.sum() < 10:
        continue
    rk_d = np.argsort(np.argsort(d[s]))
    res_ = []
    for u in live:
        v = H[s, u]
        if v.std() < 1e-3:
            continue
        rk_v = np.argsort(np.argsort(v))
        rho = np.corrcoef(rk_d, rk_v)[0, 1]
        res_.append((abs(rho), rho, u))
    res_.sort(reverse=True)
    print(" unit   rho  | none(n) " + " ".join(f"{a}..{b}" for a, b in BINS))
    for _, rho, u in res_[:10]:
        row = f" u{u:3d} {rho:+.2f} | {H[sel & ~has, u].mean():5.1f}({(sel & ~has).sum()}) "
        for a, b in BINS:
            mm = sel & has & (d >= a) & (d < b)
            row += f" {H[mm, u].mean():5.1f}({mm.sum():2d})" if mm.any() else "    -     "
        print(row)
