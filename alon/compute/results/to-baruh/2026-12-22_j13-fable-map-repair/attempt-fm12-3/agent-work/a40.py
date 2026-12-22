"""The pipe-2 / Goomba trap (x 540..720): per episode, take-off and landing data, survivors vs victims. usage: a40.py CALL"""
import sys
import numpy as np
from common import *
from desc import describe_all
call = int(sys.argv[1]) if len(sys.argv) > 1 else 2
t, r = load_trace(call)
d = describe_all(t)
ep, st, a, x = t["episode"], t["step"], t["action"], t["x_before"]
J = [2, 4, 5, 7, 9]
res = {e["episode"]: e for e in r["episodes"]}
print("ep  out   | takeoffs in 500..700: (x, wall_dx, enemy_dx, row, rand) ... | landings: (x, enemy_dx)")
for e in range(30):
    idx = np.flatnonzero((ep == e) & (x >= 500) & (x <= 720))
    if len(idx) == 0:
        print(f"{e:2d} died before"); continue
    tk, ld = [], []
    for i in idx[:-1]:
        if ep[i + 1] != e: continue
        if d["ground"][i] and not d["ground"][i + 1] and d["mr"][i + 1] < d["mr"][i] and d["mr"][i + 1] >= 0:
            tk.append((int(x[i]), int(d["wall_dx"][i]), int(d["e_any"][i]), int(d["mr"][i]), "*" if t["random"][i] else ""))
        if not d["ground"][i] and d["ground"][i + 1]:
            ld.append((int(x[i + 1]), int(d["e_dx"][i + 1]), int(d["mr"][i + 1])))
    out = "DIED" if res[e]["max_x"] < 720 else f"{res[e]['max_x']}"
    print(f"{e:2d} {out:5s} | " + " ".join(f"({a_},{b},{c},r{r_}{s})" for a_, b, c, r_, s in tk) + " | " + " ".join(f"[{a_},e{b},r{c}]" for a_, b, c in ld))
