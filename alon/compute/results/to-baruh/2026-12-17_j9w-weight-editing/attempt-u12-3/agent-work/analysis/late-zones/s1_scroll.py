"""Absolute scroll S for every picture of a call, by registration against the call-000 level panorama
(work/analysis/jump-phase/pano.npz, built from call 000 pictures; read only). Same method as jump-phase/pano.py:
candidates prev..prev+16 (first picture of an episode: 0..80), cost = mean |pic - pano(S)| over rows 12-83 outside
Mario's band (from x_before). Saves scroll_CCC.npz: S, m (= x_before - S, Mario's screen x), regcost, second.
usage: python s1_scroll.py CALL"""
import sys

import numpy as np

from lz_common import HERE, ROOT, load_trace

PX = 256 / 84.0
XMAX = 2400
R0 = 12

call = int(sys.argv[1])
t, _ = load_trace(call)
pano = np.load(ROOT / "work/analysis/jump-phase/pano.npz")["pano"]
ep = t["episode"]
pics = t["picture"]
x = t["x_before"].astype(int)
n = len(ep)
S_reg = np.zeros(n, int)
regcost = np.zeros(n, np.float32)
second = np.zeros(n, np.float32)
c = np.arange(84)
keep = (c >= 1) & (c <= 82)
for e in np.unique(ep):
    rr = np.flatnonzero(ep == e)
    prev = None
    for k, i in enumerate(rr):
        cand = np.arange(0, 81) if k == 0 else np.arange(max(0, prev), prev + 17)
        p = pics[i, R0:].astype(np.float32)
        costs = np.full(len(cand), np.inf)
        for j, Sc in enumerate(cand):
            X = np.rint(Sc + (c + 0.5) * PX - 0.5).astype(int)
            mi = x[i] - Sc
            lo, hi = np.floor((mi - 6) / PX), np.ceil((mi + 22) / PX)
            good = keep & (X >= 0) & (X < XMAX) & ~((c >= lo) & (c <= hi))
            b = pano[R0:, np.clip(X, 0, XMAX - 1)]
            good = good & ~np.isnan(b).any(0)
            if good.sum() < 40:
                continue
            costs[j] = np.abs(p[:, good] - b[:, good]).mean()
        o = np.argsort(costs)
        S_reg[i] = cand[o[0]]
        regcost[i] = costs[o[0]]
        second[i] = costs[o[1]] if len(o) > 1 else np.inf
        prev = S_reg[i]
m = x - S_reg
np.savez(HERE / f"scroll_{call:03d}.npz", S=S_reg, m=m, regcost=regcost, second=second)
print("regcost percentiles 50/90/99/max", np.percentile(regcost, [50, 90, 99, 100]).round(2))
print("gap to 2nd best p1/p5/p50", np.percentile(second - regcost, [1, 5, 50]).round(2))
print("screen x m percentiles 1/5/50/95/99", np.percentile(m, [1, 5, 50, 95, 99]).round(1))
bad = np.flatnonzero(regcost > 6)
print("rows with regcost > 6:", len(bad), [(int(ep[i]), int(x[i]), float(regcost[i])) for i in bad[:20]])
