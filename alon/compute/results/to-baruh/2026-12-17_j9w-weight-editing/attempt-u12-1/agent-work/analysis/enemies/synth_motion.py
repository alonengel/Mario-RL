"""Controlled test: does the network distinguish a descending Mario from an ascending one at the same place?
Synthetic 4-frame stacks: static background from the panorama (cameras of a recorded running sequence), Mario's
sprite (residual of a recorded airborne frame) pasted at chosen feet rows in frames 0..3 at his usual column.
Reports aPref (best A action minus best non-A action) and the top actions for each vertical pattern.
Usage: python work/analysis/enemies/synth_motion.py [EP STEP]   (EP/STEP: the recorded row whose cameras are used)"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, stack_index, qh, NAMES, write_png, montage  # noqa: E402
from enemylib import load_pano, S  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
pano = load_pano()
sidx = stack_index(tr)
w = base()
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
R0 = 12
ep_, st_ = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (9, 39)
row = int(np.flatnonzero((tr["episode"] == ep_) & (tr["step"] == st_))[0])
cams = [int(z["camera_x"][sidx[row, f]]) for f in range(4)]
xs = [int(tr["x_before"][sidx[row, f]]) for f in range(4)]
print("template row", row, "ep", ep_, "step", st_, "cameras", cams, "x", xs)
# sprite from a clean airborne frame: ep 1 step 43 (ascending over sky, x 280)
src = int(np.flatnonzero((tr["episode"] == 1) & (tr["step"] == 43))[0])
bg, _, _ = pano.background(int(z["camera_x"][src]))
P = tr["picture"][src].astype(np.float64)
t, b, c = z["mario_row_top"][src], z["mario_row_bottom"][src], z["mario_col"][src]
c0 = int(round(c)) - 3
spr = (P[R0:] - bg)[t - 1 - R0:b + 2 - R0, c0:c0 + 7].copy()
spr[np.abs(spr) < 4] = 0
sb = b + 1 - (t - 1)       # sprite rows above (and including) the feet row offset
print("sprite rows", spr.shape, "feet offset", sb)


def make(feet_rows, sprite=True):
    out = np.zeros((4, 84, 84), np.float64)
    for f in range(4):
        g, _, _ = pano.background(cams[f])
        img = np.full((84, 84), 0.0)
        img[:R0] = tr["picture"][sidx[row, f]][:R0]       # keep the HUD
        img[R0:] = g
        if sprite and feet_rows[f] is not None:
            col = (xs[f] - cams[f] + 8 + 0.5) / S - 0.5 - 0.15
            cl = int(round(col)) - 3
            r_top = feet_rows[f] - (spr.shape[0] - 2)
            img[r_top:r_top + spr.shape[0], cl:cl + 7] += spr
        out[f] = img
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


patterns = {
    "ground (72,72,72,72)": [72, 72, 72, 72],
    "rise low (72,68,62,56)": [72, 68, 62, 56],
    "rise high (56,50,46,44)": [56, 50, 46, 44],
    "apex (45,44,44,45)": [45, 44, 44, 45],
    "fall high (44,46,50,56)": [44, 46, 50, 56],
    "fall low (50,56,62,68)": [50, 56, 62, 68],
    "fall landing (56,62,68,72)": [56, 62, 68, 72],
    "rise mid (68,62,56,50)": [68, 62, 56, 50],
    "fall mid (50,56,62,68)": [50, 56, 62, 68],
    "hover mid (60,60,60,60)": [60, 60, 60, 60],
}
obs = np.stack([make(v) for v in patterns.values()])
q, h = qh(w, obs)
real, _ = qh(w, tr["picture"][sidx[row]][None])
print(f"real observation: top {[(NAMES[a], round(float(real[0][a]), 2)) for a in np.argsort(-real[0])[:3]]} aPref {real[0][HA].max() - real[0][~HA].max():.2f}")
for k, name in enumerate(patterns):
    od = np.argsort(-q[k])[:3]
    print(f"{name:28s} aPref {q[k][HA].max() - q[k][~HA].max():+6.2f} | top {' '.join(f'{NAMES[a]}={q[k][a]:.2f}' for a in od)}")
# which units differ most between 'rise mid' and 'fall mid' (same rows, reversed order)
i_r, i_f = list(patterns).index("rise mid (68,62,56,50)"), list(patterns).index("fall mid (50,56,62,68)")
d = h[i_f] - h[i_r]
print("units most higher for FALL than RISE (same 4 heights, reversed order):", [(int(u), round(float(d[u]), 2), round(float(h[i_f][u]), 2)) for u in np.argsort(-d)[:8]])
print("units most higher for RISE than FALL:", [(int(u), round(float(-d[u]), 2), round(float(h[i_r][u]), 2)) for u in np.argsort(d)[:8]])
write_png(HERE / "img" / "synth_motion.png", montage([np.clip((obs[k, f].astype(np.float32) - 20) * 1.4, 0, 255).astype(np.uint8)[30:84] for k in (i_r, i_f) for f in range(4)], cols=4, scale=3, fill=255))
