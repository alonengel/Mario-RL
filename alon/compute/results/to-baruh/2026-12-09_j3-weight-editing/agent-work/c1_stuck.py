"""How long does Mario stand still (x unchanged) and where? usage: c1_stuck.py CALL"""
import json
import sys

import numpy as np

call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz")
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, x, act, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
tot = {}
print("ep: (x where stuck, decisions stuck, share of J while stuck) ... | end")
for r in res["episodes"]:
    m = np.flatnonzero(ep == r["episode"])
    xs = x[m]
    out, i = [], 0
    while i < len(xs) - 1:
        j = i
        while j + 1 < len(xs) and abs(int(xs[j + 1]) - int(xs[i])) <= 2:
            j += 1
        if j - i >= 4:
            out.append((int(xs[i]), j - i, float(act[m[i:j + 1]].mean())))
            tot[int(xs[i]) // 10 * 10] = tot.get(int(xs[i]) // 10 * 10, 0) + (j - i)
        i = j + 1
    print(f"ep {r['episode']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:5s}: " + " ".join(f"({a},{b},{c:.2f})" for a, b, c in out))
print("total decisions stuck by place:", dict(sorted(tot.items())))
print("total decisions:", len(x), " stuck:", sum(tot.values()))
