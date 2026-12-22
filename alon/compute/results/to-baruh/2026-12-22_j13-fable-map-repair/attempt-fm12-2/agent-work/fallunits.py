"""Per unit: on-rate just before landing vs while rising vs while standing (baseline, awake states)."""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
f, valid, L, since, rk, stand, prel, prel2, t = setup(0)
w = dict(np.load("base.npz"))
W8 = w["8.weight"]
h = t["hidden"]
non = (h > 0.05).sum(1)
ok = valid & L["ok"] & (non >= 20)
rise = ok & (rk >= 0)
pre = ok & (prel | prel2)
fall = ok & (L["drow"] > 0) & ~L["below"]
apex = ok & (since >= 1) & (since <= 2) & ~L["below"]
st = ok & stand
st_en = st & (L["edist"] <= 4)
print("n: rise", rise.sum(), "pre-landing", pre.sum(), "falling (row down, air)", fall.sum(), "standing", st.sum(), "standing enemy<=4", st_en.sum())
th = 0.5
on = lambda m: (h[m] > th).mean(0)
target = np.minimum(on(pre), on(fall))
score = target - np.maximum(on(rise), on(st))
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].mean(0) - W8[N].mean(0)
print("unit  on: pre-land  falling  apex  rise  stand  stand+enemy | mean act pre / rise / stand | dA")
for u in np.argsort(-score)[:30]:
    print(f"{u:4d}      {on(pre)[u]:.2f}     {on(fall)[u]:.2f}    {on(apex)[u]:.2f}  {on(rise)[u]:.2f}  {on(st)[u]:.2f}   {on(st_en)[u]:.2f}      | {h[pre, u].mean():6.2f} {h[rise, u].mean():6.2f} {h[st, u].mean():6.2f} | {dA[u]:+.2f}")
