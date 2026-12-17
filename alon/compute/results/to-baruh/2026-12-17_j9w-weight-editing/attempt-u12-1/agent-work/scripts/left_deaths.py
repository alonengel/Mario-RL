"""For each death in a call: greedy (non-random) left actions in the last N decisions; overall left usage in play.
Usage: python left_deaths.py CALL [N]"""
import sys
import numpy as np
from util import load_call, NAMES

call = int(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
res, tr = load_call(call)
ep, act, rnd, xb, q = tr["episode"], tr["action"], tr["random"], tr["x_before"], tr["q"]
LEFT = {6, 7, 8, 9}
tot_left_deaths = 0
for r in res["episodes"]:
    e = r["episode"]
    m = np.flatnonzero(ep == e)[-N:]
    lefts = [(int(tr["step"][i]), int(xb[i]), NAMES[act[i]]) for i in m if act[i] in LEFT and not rnd[i]]
    rl = [(int(tr["step"][i]), NAMES[act[i]]) for i in m if act[i] in LEFT and rnd[i]]
    if lefts:
        tot_left_deaths += 1
    print(f"ep {e:2d} max {r['max_x']:4d} {r['end']:5s} greedy-left in last {N}: {lefts}  random-left: {rl}")
print("deaths with a greedy left action in the last", N, "decisions:", tot_left_deaths)
play = (q.max(1) >= 5) & ~rnd
g = q.argmax(1)
print("playing decisions", play.sum(), "greedy left", np.isin(g[play], list(LEFT)).sum())
