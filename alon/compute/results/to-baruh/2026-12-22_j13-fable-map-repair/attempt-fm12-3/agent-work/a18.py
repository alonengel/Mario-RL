"""Counterfactual probe on REAL frames: keep everything, move only Mario in the 3 older frames.
Saves conv3 features for each (base state, variant) so that Mario-motion features can be studied in real contexts."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(0)
w = load_w()
s, valid = stacks(t)
rng = np.random.default_rng(0)
ok = valid & (t["step"] < 400)
# single small Mario in every frame
def mpos(p):
    ms = np.argwhere(p == 3)
    return (int(ms[0, 0]), int(ms[0, 1])) if len(ms) == 1 else None
cand = [i for i in np.flatnonzero(ok) if all(mpos(s[i, f]) is not None for f in range(4))]
sel = rng.choice(cand, size=1500, replace=False)
VAR = {"still": (0, 0, 0),
       "fallA": (-1, -1, -1), "fallB": (-1, -1, 0), "fallC": (-3, -2, -1), "fallD": (-2, -1, -1), "fallE": (-2, -1, 0), "fallG": (-1, 0, 0), "fallH": (-2, -2, -1), "fallI": (-1, -1, 0),
       "riseA": (1, 1, 1), "riseB": (1, 1, 0), "riseC": (3, 2, 1), "riseD": (2, 1, 1), "riseE": (2, 1, 0), "riseG": (1, 0, 0), "riseH": (2, 2, 1)}
names = list(VAR)
maps, meta = [], []
for i in sel:
    base = s[i].copy()
    pos = [mpos(base[f]) for f in range(4)]
    r3, c3_ = pos[3]
    clean = base.copy()
    for f in range(3):
        clean[f][clean[f] == 3] = 0
    for vi, n in enumerate(names):
        v = clean.copy(); good = True
        for f in range(3):
            rr = r3 + VAR[n][f]; cc = pos[f][1]
            if not (0 <= rr <= 12) or clean[f, rr, cc] != 0:
                good = False; break
            v[f, rr, cc] = 3
        if good:
            maps.append(v); meta.append((i, vi, r3, c3_))
maps = np.stack(maps); meta = np.array(meta)
c3, _ = feats(w, maps)
print("variants", maps.shape, "c3", c3.shape)
np.savez_compressed("work/cf.npz", c3=c3.astype(np.float16), meta=meta, names=np.array(names), maps=maps)
