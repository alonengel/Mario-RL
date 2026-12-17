"""Conv-level view of the synthetic rise/fall test: which of the 3136 conv features differ between a falling and a
rising Mario at the same heights (synthetic stacks of synth_motion.py), and do the same features separate real
descending from real ascending rows (feat_nonstuck.npy from conv_motion.py)? Statistics only.
Usage: python work/analysis/enemies/synth_conv.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, stack_index, features  # noqa: E402
from enemylib import load_pano, S  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
pano = load_pano()
sidx = stack_index(tr)
w = base()
R0 = 12
src = int(np.flatnonzero((tr["episode"] == 1) & (tr["step"] == 43))[0])
bg, _, _ = pano.background(int(z["camera_x"][src]))
P = tr["picture"][src].astype(np.float64)
t, b, c = z["mario_row_top"][src], z["mario_row_bottom"][src], z["mario_col"][src]
c0 = int(round(c)) - 3
spr = (P[R0:] - bg)[t - 1 - R0:b + 2 - R0, c0:c0 + 7].copy()
spr[np.abs(spr) < 4] = 0


def stack(row, feet):
    out = np.zeros((4, 84, 84))
    for f in range(4):
        r = sidx[row, f]
        cam = int(z["camera_x"][r])
        g, _, _ = pano.background(cam)
        img = np.zeros((84, 84))
        img[:R0] = tr["picture"][r][:R0]
        img[R0:] = g
        col = (tr["x_before"][r] - cam + 8 + 0.5) / S - 0.5 - 0.15
        cl = int(round(col)) - 3
        rt = feet[f] - (spr.shape[0] - 2)
        img[rt:rt + spr.shape[0], cl:cl + 7] += spr
        out[f] = img
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# templates: several running rows (cameras) along the level where Mario runs right at full speed
tmpl = [(9, 39), (8, 38), (16, 45), (2, 69), (1, 52), (12, 255), (9, 125)]
rise_sets = [[68, 62, 56, 50], [62, 56, 50, 46], [56, 50, 46, 44]]
fall_sets = [list(reversed(s)) for s in rise_sets]
Fr, Ff = [], []
for e, s in tmpl:
    row = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    for rs, fs in zip(rise_sets, fall_sets):
        Fr.append(stack(row, rs))
        Ff.append(stack(row, fs))
Fr = features(w, np.stack(Fr))
Ff = features(w, np.stack(Ff))
d = (Ff - Fr)                      # fall minus rise, paired
md = d.mean(0)
cons = (np.sign(d) == np.sign(md)[None, :]).mean(0)
print("paired synthetic stacks:", len(d), " mean |feature|", np.abs(Fr).mean(), " mean |fall-rise|", np.abs(d).mean())
top = np.argsort(-np.abs(md))[:15]
F = np.load(HERE / "feat_nonstuck.npy").astype(np.float32).reshape(-1, 3136)
rows = np.load(HERE / "feat_nonstuck_rows.npy")
desc = z["descending"][rows]
asc = z["ascending"][rows]
print("feature (c,i,j) | synthetic mean fall-rise, sign consistency | real desc mean, asc mean, d'(desc-asc)")
for k in top:
    cc, ii, jj = k // 49, (k % 49) // 7, k % 7
    a, bb = F[desc, k], F[asc, k]
    dp = (a.mean() - bb.mean()) / np.sqrt(0.5 * (a.var() + bb.var()) + 1e-9)
    print(f"  ({cc:2d},{ii},{jj}) | {md[k]:+.3f} {cons[k]:.2f} | {a.mean():.3f} {bb.mean():.3f} {dp:+.2f}")
