"""Cell decomposition in the far region (x >= 1424, calls 0-4, far features of cache3): for every live unit, the summed
contribution of the 'Mario block' grid cells (rows 5-6, cols 1-4; Mario's feet are in grid rows 5-6 and his picture
column is about 38-43 here) at:
  LAND  = touchdown rows (state-table landing flag, or on_ground after an airborne descending row), non-stuck
  POST1 = the decision after a LAND row
  JS    = jump starts; K1/K2 = the next 1/2 decisions of a jump that keeps holding A
  FALLN = descending rows with feet row 60-70 (the last 1-2 falling decisions)
  RISEN = ascending rows with feet row 60-70
  F2T   = the 5 far A-held landings (c0e2 s412, c2e21 s218, c2e24 s364, c4e4 s198, c4e24 s342)
Prints per unit: mean block contribution per set, and the separation (min over LAND minus max over JS/K1/K2/POST1).
Also prints the full 7x7 cell decomposition of unit 139 for the 5 F2T rows and a few far K1 rows.
Usage: python work/analysis/far/f09_cells.py > work/analysis/far/out_f09_cells.txt
"""
import numpy as np
from farlib import load, HERE, step

w3 = step(3)
W = w3["7.weight"].astype(np.float64).reshape(512, 64, 7, 7)
F2T = {(0, 2, 412), (2, 21, 218), (2, 24, 364), (4, 4, 198), (4, 24, 342)}
feats, sets, ids = [], [], []
for call in range(5):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache3_{call:03d}.npz"))
    fr = c["far_rows"]
    if len(fr) == 0:
        continue
    f = c["far_feat"].astype(np.float64)
    keep = tr["x_before"][fr] >= 1424
    fr, f = fr[keep], f[keep]
    n = len(tr["episode"])
    prev = np.full(n, -1)
    same = (tr["episode"][1:] == tr["episode"][:-1]) & (tr["step"][1:] == tr["step"][:-1] + 1)
    prev[1:][same] = np.arange(n - 1)[same]
    og, air, desc, asc = (z[k].astype(bool) for k in ("on_ground", "airborne", "descending", "ascending"))
    land = z["landing"].astype(bool) | (og & (prev >= 0) & air[np.maximum(prev, 0)] & desc[np.maximum(prev, 0)])
    land &= prev >= 0
    js = z["jump_start"].astype(bool)
    ft = z["mario_row_bottom"]
    for k, i in enumerate(fr):
        p = prev[i]
        lab = []
        key = (call, int(tr["episode"][i]), int(tr["step"][i]))
        if key in F2T:
            lab.append("F2T")
        if land[i]:
            lab.append("LAND")
        if p >= 0 and land[p]:
            lab.append("POST1")
        if js[i]:
            lab.append("JS")
        if p >= 0 and js[p] and z["holds_A"][i]:
            lab.append("K1")
        pp = prev[p] if p >= 0 else -1
        if pp >= 0 and js[pp] and z["holds_A"][p] and z["holds_A"][i]:
            lab.append("K2")
        if desc[i] and 60 <= ft[i] <= 70:
            lab.append("FALLN")
        if asc[i] and 60 <= ft[i] <= 70:
            lab.append("RISEN")
        feats.append(f[k])
        sets.append(lab)
        ids.append(key)
F = np.array(feats).reshape(-1, 64, 7, 7)
live = np.flatnonzero(np.abs(w3["9.weight"]).sum(0) > 0)
live = [u for u in range(512) if np.linalg.norm(w3["7.weight"][u]) > 2 and u not in (0, 1, 2, 4, 7, 10)]
names = ["F2T", "LAND", "POST1", "JS", "K1", "K2", "FALLN", "RISEN"]
idx = {nm: [k for k, s in enumerate(sets) if nm in s] for nm in names}
print("far rows", len(sets), {nm: len(v) for nm, v in idx.items()})
blk = (slice(5, 7), slice(1, 5))
res_rows = []
for u in live:
    C = np.einsum("ncij,cij->nij", F, W[u])
    b = C[:, blk[0], blk[1]].sum((1, 2))
    m = {nm: b[idx[nm]] for nm in names}
    sep = m["LAND"].min() - max(m["JS"].max(), m["K1"].max(), m["K2"].max(), m["POST1"].max())
    sepF = m["F2T"].min() - max(m["JS"].max(), m["K1"].max(), m["K2"].max(), m["POST1"].max())
    res_rows.append((sepF, sep, u, {nm: m[nm].mean() for nm in names}))
res_rows.sort(key=lambda r: -r[0])
print("unit  sep(F2T)  sep(LAND)  | block means: " + " ".join(f"{nm:>6s}" for nm in names))
for sepF, sep, u, mm in res_rows[:20]:
    print(f"{u:4d} {sepF:8.2f} {sep:8.2f}   | " + " ".join(f"{mm[nm]:6.1f}" for nm in names))
# unit 139 full decomposition
C = np.einsum("ncij,cij->nij", F, W[139])
b0 = w3["7.bias"][139]
for nm in ("F2T", "K1", "POST1"):
    print(f"\n--- unit 139 cell contributions, {nm} rows (pre = sum + bias {b0:+.2f}) ---")
    for k in idx[nm][:6]:
        print(f"{ids[k]} pre {C[k].sum() + b0:+.1f}  Mario block {C[k][5:7, 1:5].sum():+.1f}  rows0-4/cols5-6 "
              f"{C[k][0:5, 5:7].sum():+.1f}")
        for r in range(7):
            print("   " + " ".join(f"{C[k][r, c]:+5.1f}" for c in range(7)))
