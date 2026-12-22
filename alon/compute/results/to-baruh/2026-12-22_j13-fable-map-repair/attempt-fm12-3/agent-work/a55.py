"""Freeze test: for every pooled map in which Mario STANDS on something, build the motionless version (newest map copied
into all 4 frames) and compute conv3.  A feature that is to signal 'Mario is coming down' must be silent on all of them,
otherwise it could block a jump for ever in a motionless picture.  Saves per-feature rates, split by Mario column."""
import numpy as np
from common import *
z = np.load("work/pool4.npz"); S = z["S"]
w = load_w()
uniq = {}
for i in range(len(S)):
    uniq.setdefault(S[i, 3].tobytes(), i)
idx = np.array(sorted(uniq.values()))
maps = S[idx, 3]
sup = np.zeros(len(maps), bool); mcol = np.full(len(maps), -1); mrow = np.full(len(maps), -1)
for n, p in enumerate(maps):
    ms = np.argwhere(p == 3)
    if len(ms) == 1:
        r, c = ms[0]
        mcol[n], mrow[n] = c, r
        sup[n] = r + 1 <= 12 and p[r + 1, c] == 1
maps, mcol, mrow = maps[sup], mcol[sup], mrow[sup]
frozen = np.repeat(maps[:, None], 4, axis=1)
print("standing maps:", len(maps), "| by Mario col:", np.bincount(mcol, minlength=16), "| ground-level:", int((mrow == 10).sum()), "elevated:", int((mrow < 10).sum()))
acts = []
for a in range(0, len(frozen), 4000):
    c3, _ = feats(w, frozen[a:a + 4000])
    acts.append(c3.astype(np.float16))
c3 = np.concatenate(acts).astype(np.float32)
np.savez_compressed("work/freeze.npz", c3=c3.astype(np.float16), mcol=mcol, mrow=mrow, maps=maps)
rate = (c3 > 0.3).mean(0)
print("features silent (>0.3 never) on all standing-frozen maps:", int((rate == 0).sum()), "of 3584")
for k in (11, 42, 61, 20, 8, 63, 44, 47, 46, 58, 23, 0):
    print(f"ch {k}: rate(>0.3) by cell; max activation by cell")
    print(np.round(rate[k], 3))
