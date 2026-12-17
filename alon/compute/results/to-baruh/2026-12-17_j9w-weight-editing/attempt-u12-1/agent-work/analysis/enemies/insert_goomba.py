"""Enemy insertion test: paste a Goomba sprite (taken from a recorded frame, as a residual over the static background)
at a fixed distance ahead of Mario into all 4 frames of observations that have no enemy (x 60..230, ground running),
walking left 2.4 px per decision, and measure how Q changes. Tests whether the network has a position-independent
'enemy ahead -> jump' feature.
Usage: python work/analysis/enemies/insert_goomba.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES, stack_index, valid_rows, qh, base, write_png, montage  # noqa: E402
from enemylib import load_pano, load_objs, S  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
o, by_row = load_objs()
pano = load_pano()
sidx = stack_index(tr)
w = base()
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
xb = tr["x_before"]
# --- sprite: ep 0 step 45 (Goomba at cols 51..57 rows 66..73 on sky)
src = int(np.flatnonzero((tr["episode"] == 0) & (tr["step"] == 45))[0])
bg, exact, unst = pano.background(int(z["camera_x"][src]))
P = tr["picture"][src].astype(np.float64)
R0 = 12
res_ = P[R0:] - bg
r0, r1, c0, c1 = 66, 73, 50, 58
patch = res_[r0 - R0:r1 - R0, c0:c1].copy()
patch[np.abs(patch) < 5] = 0
# sprite level x (left edge) in the source frame: detected object
js = [j for j in by_row[src] if o["bottom"][j] >= 66]
src_lx = float(o["lx"][js[0]])
src_col = (src_lx - z["camera_x"][src]) / S
print("sprite from row", src, "object left col", round(src_col, 2), "patch cols", c0, c1, "nonzero", int((patch != 0).sum()))
print(np.round(patch).astype(int))
off_col = c0 - src_col   # patch column 0 relative to the object's left column

# --- test rows: x 60..230, valid, no detected object with bottom >= 60 in any of the 4 frames, qmax > 50
vr = valid_rows(tr)
cand = []
for i in vr:
    if not (60 <= xb[i] <= 230) or tr["q"][i].max() < 50:
        continue
    if any(o["bottom"][j] >= 60 for f in range(4) for j in by_row.get(int(sidx[i, f]), [])):
        continue
    cand.append(i)
cand = np.array(cand)
print("test rows", len(cand), "on ground", int(z["on_ground"][cand].sum()))
obs = tr["picture"][sidx[cand]]
q0, _ = qh(w, obs)


def paste(obs, d):
    out = obs.astype(np.float64).copy()
    for k, i in enumerate(cand):
        xg = xb[i] + d
        for f in range(4):
            r = sidx[i, f]
            xf = xg + 2.4 * (3 - f)            # older frames: Goomba further right
            col = (xf - z["camera_x"][r]) / S + off_col
            cl = int(round(col))
            if cl < 0 or cl + patch.shape[1] > 84:
                continue
            out[k, f, r0:r1, cl:cl + patch.shape[1]] += patch
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apref(q):
    return q[:, HA].max(1) - q[:, ~HA].max(1)


og = z["on_ground"][cand]
print(f"baseline: aPref mean {apref(q0).mean():+.2f}; greedy A {HA[q0.argmax(1)].mean():.2f}")
imgs = []
for d in (16, 32, 48, 64, 96, 128):
    ob = paste(obs, d)
    q1, _ = qh(w, ob)
    dq = (q1 - q1.mean(1, keepdims=True)) - (q0 - q0.mean(1, keepdims=True))
    dap = apref(q1) - apref(q0)
    print(f"Goomba at +{d:3d}px: dQcentred mean {dq.mean(0)} | dAPref all {dap.mean():+.2f} ground {dap[og].mean():+.2f} air {dap[~og].mean():+.2f}"
          f" | greedy A {HA[q1.argmax(1)].mean():.2f} (was {HA[q0.argmax(1)].mean():.2f}) | qmax change {(q1.max(1)-q0.max(1)).mean():+.2f}"
          f" | argmax changed {(q1.argmax(1)!=q0.argmax(1)).mean():.2f}")
    imgs.append(ob[len(cand) // 2, 3][40:84])
write_png(HERE / "img" / "insert_check.png", montage([np.clip((im.astype(np.float32) - 20) * 1.4, 0, 255).astype(np.uint8) for im in imgs], cols=3, scale=3, fill=255))
