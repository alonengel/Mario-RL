"""Summarise a scoring call: per-episode end, plus the last decisions of each game."""
import json, sys
import numpy as np

call = sys.argv[1]
tail = int(sys.argv[2]) if len(sys.argv) > 2 else 0
res = json.load(open(f"log/calls/{call}/result.json"))
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
d = q[:, 1] - q[:, 0]
print("all decisions:", len(ep), "frac action1", act.mean().round(3), "frac greedy1", (d > 0).mean().round(3))
for r in res["episodes"]:
    m = ep == r["episode"]
    xs = xb[m]
    print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} last_x {xs[-1]:4d} {r['end']:10s}"
          f" jumpfrac {act[m].mean():.2f}")
    if tail:
        idx = np.flatnonzero(m)[-tail:]
        print("    x   :", " ".join(f"{v:4d}" for v in xb[idx]))
        print("    act :", " ".join(f"{'R' if r_ else ' '}{a:3d}" for a, r_ in zip(act[idx], rnd[idx])))
        print("    dq  :", " ".join(f"{v:4.1f}"[:4] for v in d[idx]))
