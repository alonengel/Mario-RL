"""Summarize a scoring call: per-episode ends, where deaths happen, and the decisions just before each death."""
import json, sys
import numpy as np
call = sys.argv[1]
root = f"<packet>/log/calls/{call}"
res = json.load(open(f"{root}/result.json"))
t = np.load(f"{root}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
for r in res["episodes"]:
    print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']}")
ends = sorted((r["max_x"], r["end"], r["episode"]) for r in res["episodes"])
print("sorted ends:", [(m, e[0], i) for m, e, i in ends])
if len(sys.argv) > 2:
    n = int(sys.argv[2])
    for r in res["episodes"]:
        if r["end"] == "flag":
            continue
        m = ep == r["episode"]
        idx = np.flatnonzero(m)[-n:]
        print(f"--- ep {r['episode']} end {r['end']} max_x {r['max_x']}")
        print("   x:", xb[idx].tolist())
        print("   a:", act[idx].tolist(), " rand:", np.flatnonzero(rnd[idx]).tolist())
        print("  dQ:", np.round(q[idx, 1] - q[idx, 0], 2).tolist())
