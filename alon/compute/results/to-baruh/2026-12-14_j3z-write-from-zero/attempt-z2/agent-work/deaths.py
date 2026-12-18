"""Summarise a scoring call: where each game ended and the last decisions before it.
usage: python work/deaths.py CALL [n_last] [episode ...]"""
import json
import sys

import numpy as np

call = sys.argv[1]
nlast = int(sys.argv[2]) if len(sys.argv) > 2 else 0
only = [int(a) for a in sys.argv[3:]]
res = json.load(open(f"log/calls/{call}/result.json"))
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic, hid = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture", "hidden"))
try:
    units = np.load(f"work/units_{call}.npy", allow_pickle=True)
except OSError:
    units = None
CH = np.array(list(".#eM"))


def mario(p):
    ys, xs = np.nonzero(p == 3)
    return (int(ys.max()), int(xs[ys.argmax()]), len(ys)) if len(ys) else None


print(f"call {call}: score {res['score']} median {res['median']} max {res['max']} finished {res['finished_level']}")
ends = sorted(res["episodes"], key=lambda r: r["max_x"])
print("max_x sorted:", [r["max_x"] for r in ends])
for r in res["episodes"]:
    e = r["episode"]
    idx = np.flatnonzero(ep == e)
    last = idx[-1]
    print(f"ep {e:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} last x {x[last]} "
          f"mario {mario(pic[last])} random actions {int(rnd[idx].sum())}")
    if nlast and (not only or e in only):
        for i in idx[-nlast:]:
            p = pic[i]
            en = [(int(a), int(b)) for a, b in zip(*np.nonzero(p == 2))]
            fired = ""
            if units is not None:
                fired = " ".join(f"{units[u][0]}@{units[u][1]},{units[u][2]}" for u in np.flatnonzero(hid[i] > 0))
            print(f"    st {step[i]:4d} x {x[i]:4d} a {act[i]}{'R' if rnd[i] else ' '} mario {mario(p)} en {en} {fired}")
        for i in idx[-3:]:
            print("\n".join("      " + "".join(CH[row]) for row in pic[i]))
            print()
