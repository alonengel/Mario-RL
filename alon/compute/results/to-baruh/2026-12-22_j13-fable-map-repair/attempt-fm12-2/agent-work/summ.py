"""Summarise a scoring call: python work/summ.py NNN"""
import json
import sys

import numpy as np

np.set_printoptions(linewidth=220, precision=3, suppress=True)
call = sys.argv[1]
d = f"log/calls/{call}"
res = json.load(open(f"{d}/result.json"))
t = np.load(f"{d}/trace.npz")
ep, step, x, q, a, rnd, pic = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"], t["picture"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
print("action histogram (all):", np.bincount(a, minlength=12))
print("action histogram (policy only):", np.bincount(a[~rnd], minlength=12))
for r in res["episodes"]:
    m = ep == r["episode"]
    xs, acts, rn = x[m], a[m], rnd[m]
    # last 12 decisions
    tail = " ".join(f"{int(ac)}{'*' if rr else ''}" for ac, rr in zip(acts[-14:], rn[-14:]))
    print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} last_x {xs[-1]:4d} | tail: {tail}")
