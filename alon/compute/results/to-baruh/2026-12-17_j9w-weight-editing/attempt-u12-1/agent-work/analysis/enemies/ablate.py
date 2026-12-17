"""Input ablation: erase detected enemies (all 4 frames) and recompute Q / hidden with the exact forward().
Rows: valid rows (full stack) whose newest frame has a ground-level object (bottom row >= 66) with left edge
in [-30, +140] px of Mario's x. Writes work/analysis/enemies/ablate_000.npz and a check image of a few rows.
Usage: python work/analysis/enemies/ablate.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, valid_rows, stack_index, qh, base, write_png, montage  # noqa: E402
from enemylib import load_pano, load_objs, ground_enemies, erase  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
o, by_row = load_objs()
pano = load_pano()
xb = tr["x_before"]
vr = valid_rows(tr)
sidx = stack_index(tr)
sel, rel = [], []
for i in vr:
    g = ground_enemies(o, by_row, i, xb[i], lo=-30, hi=140)
    if g:
        sel.append(i)
        rel.append(g[0][0])
sel = np.array(sel)
rel = np.array(rel)
print("rows with a ground enemy in [-30,140]:", len(sel))
obs = tr["picture"][sidx[sel]]            # (n,4,84,84)
abl = obs.copy()
bgc = {}
nchg = np.zeros(len(sel), int)
for k, i in enumerate(sel):
    for f in range(4):
        r = sidx[i, f]
        if r != i and bgc and int(z["camera_x"][r]) not in bgc and len(bgc) > 200:
            bgc.clear()
        abl[k, f], c = erase(obs[k, f], r, z, o, by_row, pano, bgc)
        nchg[k] += c
w = base()
q0, h0 = qh(w, obs)
q1, h1 = qh(w, abl)
print("check: max |q0 - recorded q| =", np.abs(q0 - tr["q"][sel]).max())
np.savez_compressed(HERE / "ablate_000.npz", rows=sel, rel=rel, q0=q0, q1=q1, h0=h0, h1=h1, nchg=nchg)
# check image: 8 rows, original newest frame vs ablated newest frame
pick = np.linspace(0, len(sel) - 1, 8).astype(int)
ims = []
for k in pick:
    ims += [obs[k, 3][40:84], abl[k, 3][40:84]]
write_png(HERE / "img" / "ablate_check.png", montage([np.clip((im.astype(np.float32) - 20) * 1.4, 0, 255).astype(np.uint8) for im in ims], cols=4, scale=3, fill=255))
for k in pick:
    print("check row", sel[k], "ep", tr["episode"][sel[k]], "step", tr["step"][sel[k]], "x", xb[sel[k]], "rel", rel[k], "pixels changed", nchg[k])
