import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
np.set_printoptions(linewidth=250, suppress=True, precision=2)
call, ep, s, code = samples([0])
grid = np.arange(0, 1272, 6.0)
res = []
for e in np.unique(ep):
    skip = ep == e
    T, ok = [], []
    for sc in grid:
        tpl, n = template_at(sc, call, ep, s, code, half=3.0, skip=skip)
        if tpl is not None and n >= 1:
            T.append(tpl); ok.append(sc)
    T = np.array(T); ok = np.array(ok)
    me = np.flatnonzero(skip & (s <= ok.max()))
    if len(me) == 0: continue
    d = np.linalg.norm(code[me][:, None] - T[None], axis=2)
    # restrict the search to templates within 150 px of the truth: local resolution without far aliasing
    local = np.abs(ok[None] - s[me][:, None]) <= 150
    dl = np.where(local, d, np.inf)
    res.append(np.c_[s[me], ok[dl.argmin(1)] - s[me], dl.min(1), ok[d.argmin(1)] - s[me], d.min(1)])
res = np.concatenate(res)
print("region of s | n | local position error: median |e|, p90, p99 | distance to local nearest p50 p99 | share where a far template (>150 px) is nearer")
for lo, hi in ((0, 1), (1, 60), (60, 150), (150, 300), (300, 450), (450, 600), (600, 760), (760, 900), (900, 1050), (1050, 1272)):
    m = (res[:, 0] >= lo) & (res[:, 0] < hi)
    if m.sum() < 5: continue
    e = np.abs(res[m, 1])
    faralias = np.abs(res[m, 3]) > 150
    print(f"{lo:5d}-{hi:5d} n {m.sum():4d} | {np.median(e):5.1f} {np.percentile(e,90):5.1f} {np.percentile(e,99):5.1f} | {np.median(res[m,2]):.2f} {np.percentile(res[m,2],99):.2f} | {faralias.mean():.2f}")
