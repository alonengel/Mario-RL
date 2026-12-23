"""Per-episode report of a call: where it ended and the last frames before the end."""
import sys, json, numpy as np
sys.path.insert(0, "work")
from util import *
call = int(sys.argv[1]); nlast = int(sys.argv[2]) if len(sys.argv) > 2 else 8
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy"); E = np.load(f"work/E{call}.npy")
res = json.load(open(f"log/calls/{call:03d}/result.json"))
x = t["x_before"]; ep = t["episode"]; st = t["step"]; SC = 256 / 84.0
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
mx = np.array([r["max_x"] for r in res["episodes"]])
print("max_x sorted:", np.sort(mx).tolist())
for r in res["episodes"]:
    e = r["episode"]; m = np.flatnonzero(ep == e)
    tail = []
    for i in m[-nlast:]:
        en = f"e{S[i] + E[i,1]*SC - x[i]:+.0f}" if E[i, 2] > 350 else ""
        tail.append(f"{x[i]}/{S[i]:.0f}/a{t['action'][i]}{'*' if t['random'][i] else ''}/h{67 - M[i,0]:.0f}{en}")
    print(f"ep{e:2d} {r['end']:10s} max_x {r['max_x']:4d} len {r['length']:4d} start {r['start_steps']:2d} | " + "  ".join(tail))
