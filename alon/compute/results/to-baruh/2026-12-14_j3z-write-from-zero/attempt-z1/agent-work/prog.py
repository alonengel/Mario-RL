"""Per-game summary of a call: where it ended, where time was lost.   prog.py CALL"""
import json
import sys
from collections import Counter

import numpy as np

call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
res = json.load(open(f"log/calls/{call}/result.json"))
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
print(f"call {call} score {res['score']} median {res['median']} finished {res['finished_level']}")
ends = Counter()
for r in res["episodes"]:
    e = r["episode"]
    idx = np.flatnonzero(ep == e)
    xs = x[idx]
    # stalls: runs where x does not grow for >= 12 decisions
    stalls, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and abs(int(xs[j + 1]) - int(xs[i])) <= 3:
            j += 1
        if j - i >= 12:
            stalls.append((int(xs[i]), j - i))
        i = j + 1
    last = idx[-1]
    p = pic[last]
    my, mx = np.nonzero(p == 3)
    mpos = (int(my.max()), int(mx[my.argmax()])) if len(my) else None
    en = [(int(a), int(b)) for a, b in zip(*np.nonzero(p == 2))]
    print(f"ep {e:2d} {r['end']:10s} max_x {r['max_x']:4d} last_x {int(xs[-1]):4d} len {r['length']:4d} "
          f"jumps% {100 * act[idx].mean():3.0f} mario {mpos} enemies {en} rnd_last5 {rnd[idx[-5:]].astype(int).tolist()} "
          f"stalls {stalls}")
    ends[(r["end"], int(xs[-1]) // 100 * 100)] += 1
print("ends by x bucket:", sorted(ends.items(), key=lambda kv: kv[0][1]))
