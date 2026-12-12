import sys, json
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]); tail = int(sys.argv[2]) if len(sys.argv) > 2 else 25
eps = [int(a) for a in sys.argv[3:]]
folder = f"log/calls/{call:03d}"
res = json.load(open(f"{folder}/result.json"))
t = np.load(f"{folder}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
for r in res["episodes"]:
    m = ep == r["episode"]
    print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} last_x {xb[m][-1]:4d} {r['end']:10s} jumpfrac {act[m].mean():.2f} rand {rnd[m].sum()}")
for e in eps:
    m = np.where(ep == e)[0][-tail:]
    print("--- episode", e)
    for i in m:
        print(f"  step {st[i]:4d} x {xb[i]:4d} q0 {q[i,0]:7.3f} q1 {q[i,1]:7.3f} d {q[i,1]-q[i,0]:+7.3f} act {act[i]} {'R' if rnd[i] else ''}")
