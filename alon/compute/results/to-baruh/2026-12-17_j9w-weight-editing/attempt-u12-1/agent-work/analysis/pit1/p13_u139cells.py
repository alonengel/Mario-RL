"""Cell decomposition of unit 139 (and optionally another unit) over every valid row of calls 0-4.

contribution of grid cell (r, c) = sum_ch W7[u, ch*49 + r*7 + c] * feat[ch*49 + r*7 + c]  (float16 feature cache).
Parts: MARIO = rows 5-6, cols 1-4 (g1 report); SCENE = rows 0-4, cols 5-6; REST = the other cells; bias separately.
Row classes from the state tables: LANDING (state 'landing'), GROUND (on_ground, not landing), ASC (ascending),
DESC (descending), APEX (airborne, dy 0); and the pit-1 zones.
Saves u139parts.npz (per call: mario, scene, rest, total) and prints class quantiles of MARIO.
Usage: python p13_u139cells.py [UNIT]
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache, load, load_weights, TRY3

u = int(sys.argv[1]) if len(sys.argv) > 1 else 139
w = load_weights(TRY3)
W = w["7.weight"][u].astype(np.float32).reshape(64, 7, 7)
b = float(w["7.bias"][u])
mario_mask = np.zeros((7, 7), bool)
mario_mask[5:7, 1:5] = True
scene_mask = np.zeros((7, 7), bool)
scene_mask[0:5, 5:7] = True
zz = np.load(HERE / "zones.npz")
out = {}
allM, allcls = [], []
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    F = np.load(HERE / f"feat_{call:03d}.npy").astype(np.float32).reshape(-1, 64, 7, 7)
    cellc = np.einsum("nkrc,krc->nrc", F, W)  # (n, 7, 7)
    mario = cellc[:, mario_mask].sum(1)
    scene = cellc[:, scene_mask].sum(1)
    rest = cellc.reshape(len(F), -1).sum(1) - mario - scene
    total = mario + scene + rest + b
    err = np.abs(total - c["pre"][:, u]).max()
    out[f"mario_{call}"], out[f"scene_{call}"], out[f"rest_{call}"], out[f"total_{call}"] = mario, scene, rest, total
    out[f"cells_{call}"] = cellc.astype(np.float16)
    rows = c["rows"]
    land = z["landing"][rows].astype(bool)
    gnd = z["on_ground"][rows].astype(bool) & ~land
    asc = z["ascending"][rows].astype(bool)
    desc = z["descending"][rows].astype(bool)
    cls = np.full(len(rows), "other ", dtype=object)
    cls[gnd], cls[asc], cls[desc], cls[land] = "ground", "asc", "desc", "landing"
    allM.append(mario)
    allcls.append(cls)
    print(f"call {call}: max |total - cached pre| = {err:.3f}")
np.savez(HERE / f"u{u}parts.npz", **out)
M = np.concatenate(allM)
cls = np.concatenate(allcls)
print(f"\nunit {u} MARIO-cell part (rows 5-6, cols 1-4) by state class, all calls:")
for k in ["landing", "ground", "asc", "desc", "other "]:
    m = cls == k
    if m.any():
        q = np.quantile(M[m], [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        print(f"  {k:8s} n={m.sum():6d}  q01 {q[0]:7.2f} q10 {q[1]:7.2f} q25 {q[2]:7.2f} med {q[3]:7.2f} q75 {q[4]:7.2f} "
              f"q90 {q[5]:7.2f} q99 {q[6]:7.2f} max {M[m].max():7.2f}")
