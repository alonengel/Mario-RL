import json, sys
import numpy as np
np.set_printoptions(linewidth=200, suppress=True)
call = sys.argv[1] if len(sys.argv) > 1 else "000"
nlast = int(sys.argv[2]) if len(sys.argv) > 2 else 12
folder = f"log/calls/{call}"
res = json.load(open(f"{folder}/result.json"))
t = np.load(f"{folder}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
print("overall action counts (greedy only):", {names[a]: int(((act==a)&~rnd).sum()) for a in range(12)})
for r in res["episodes"]:
    e = r["episode"]
    m = ep == e
    print(f"ep {e:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} end {r['end']}")
for r in res["episodes"]:
    e = r["episode"]
    m = np.flatnonzero(ep == e)
    if r["end"] == "flag":
        continue
    print(f"\n=== ep {e} end {r['end']} max_x {r['max_x']} len {r['length']}")
    for i in m[-nlast:]:
        qs = q[i]
        order = np.argsort(-qs)
        print(f"  step {st[i]:4d} x {xb[i]:4d} act {names[act[i]]:6s}{' RAND' if rnd[i] else '     '} "
              f"top: " + ", ".join(f"{names[o]}={qs[o]:.3f}" for o in order[:4]))
