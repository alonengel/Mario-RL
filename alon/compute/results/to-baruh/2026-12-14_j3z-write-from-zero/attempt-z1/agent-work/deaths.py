"""How each game of a call ended: the last maps side by side.   deaths.py CALL [n_last] [first_row] [episodes...]"""
import json
import sys

import numpy as np

call = sys.argv[1]
n_last = int(sys.argv[2]) if len(sys.argv) > 2 else 8
row0 = int(sys.argv[3]) if len(sys.argv) > 3 else 3
only = [int(a) for a in sys.argv[4:]]
t = np.load(f"log/calls/{call}/trace.npz")
res = json.load(open(f"log/calls/{call}/result.json"))
ep, step, x, act, rnd, pic, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"], t["q"]
CH = np.array(list(".#EM"))
for r in res["episodes"]:
    e = r["episode"]
    if only and e not in only:
        continue
    idx = np.flatnonzero(ep == e)[-n_last:]
    print(f"=== ep {e}: {r['end']} max_x {r['max_x']} length {r['length']} start {r['start_steps']}")
    print("    " + " ".join(f"s{step[i]:<5d}x{x[i]:<5d}    "[:16] for i in idx))
    print("    " + " ".join((f"a{act[i]}" + ("R" if rnd[i] else " ") + f" dq{q[i][1] - q[i][0]:+7.1f}     ")[:16] for i in idx))
    for rr in range(row0, 13):
        print(f"{rr:2d}  " + " ".join("".join(CH[pic[i][rr]]) for i in idx))
print("SCORE", res["score"], "median", res["median"], "finished", res["finished_level"])
xs = sorted(r["max_x"] for r in res["episodes"])
print("max_x sorted:", xs)
