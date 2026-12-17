"""Do the conv features respond to the enemy? Erase the enemy (all 4 frames) and compare the 3136 conv features.
Rows: ablation rows with the nearest ground enemy 10..80 px ahead, Mario reliable. Reports the channels/cells with the
largest mean increase when the enemy is present, the fraction of total feature change they carry, and how
consistent the response is (fraction of rows with an increase).
Usage: python work/analysis/enemies/conv_enemy.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, stack_index, features  # noqa: E402
from enemylib import load_pano, load_objs, erase  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
a = dict(np.load(HERE / "ablate_000.npz"))
o, by_row = load_objs()
pano = load_pano()
sidx = stack_index(tr)
w = base()
sel = (a["rel"] >= 10) & (a["rel"] <= 80) & (a["nchg"] > 20) & z["mario_reliable"][a["rows"]]
rows = a["rows"][sel]
rel = a["rel"][sel]
obs = tr["picture"][sidx[rows]]
abl = obs.copy()
bgc = {}
for k, i in enumerate(rows):
    for f in range(4):
        abl[k, f], _ = erase(obs[k, f], sidx[i, f], z, o, by_row, pano, bgc)
F0 = features(w, obs).reshape(len(rows), 64, 7, 7)
F1 = features(w, abl).reshape(len(rows), 64, 7, 7)
D = F0 - F1
print("rows", len(rows), " mean |feature| orig", np.abs(F0).mean(), " mean |delta|", np.abs(D).mean())
# per channel: summed over cells
ch = D.sum((2, 3))
print("channels with the largest mean increase (enemy present):")
for c in np.argsort(-ch.mean(0))[:10]:
    print(f"  ch {c:2d} mean dsum {ch[:, c].mean():+.3f}  frac rows >0 {(ch[:, c] > 0).mean():.2f}  mean orig sum {F0[:, c].sum((1, 2)).mean():.3f}")
print("channels with the largest mean decrease:")
for c in np.argsort(ch.mean(0))[:5]:
    print(f"  ch {c:2d} mean dsum {ch[:, c].mean():+.3f}  frac rows <0 {(ch[:, c] < 0).mean():.2f}")
# where (relative to Mario's cell column) does the top channel respond?
mc = z["mario_col"][rows]
cj = np.clip(np.round((mc - 17.5) / 8).astype(int), 0, 6)
top = np.argsort(-ch.mean(0))[:4]
for c in top:
    prof = np.zeros((7, 9))
    cnt = np.zeros(9)
    for k in range(len(rows)):
        for j in range(7):
            dj = j - cj[k] + 4
            if 0 <= dj < 9:
                prof[:, dj] += D[k, c, :, j]
                cnt[dj] += 1
    print(f"ch {c}: mean delta by grid row (0..6) x column offset from Mario's cell (-4..+4):")
    print(prof / np.maximum(cnt, 1))
