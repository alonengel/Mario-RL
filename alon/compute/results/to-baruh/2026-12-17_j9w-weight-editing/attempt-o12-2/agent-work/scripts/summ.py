"""Summarize a scoring call: python summ.py CALLDIR [tail]"""
import json
import sys
from collections import Counter

import numpy as np

A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
d = sys.argv[1]
tail = int(sys.argv[2]) if len(sys.argv) > 2 else 12
res = json.load(open(f"{d}/result.json"))
t = np.load(f"{d}/trace.npz")
ep, step, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "max", res["max"], "finished", res["finished_level"])
print("decisions recorded:", len(ep))
greedy = ~rnd
print("greedy action freq:", {A[a]: c for a, c in sorted(Counter(act[greedy].tolist()).items())})
for r in res["episodes"]:
    e = r["episode"]
    m = ep == e
    print(f"ep {e:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} end {r['end']}")
    if tail > 0 and r["end"] != "flag":
        idx = np.flatnonzero(m)[-tail:]
        s = []
        for i in idx:
            qs = q[i]
            top = np.argsort(-qs)[:2]
            s.append(f"{xb[i]}:{A[act[i]]}{'*' if rnd[i] else ''}")
        print("     last:", " ".join(s))
