"""Summarize one scoring call: python analyze.py CALL [--detail]"""
import json
import sys
from collections import Counter

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=180)
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call = int(sys.argv[1])
detail = "--detail" in sys.argv
folder = f"<packet>/log/calls/{call:03d}"
res = json.load(open(folder + "/result.json"))
t = np.load(folder + "/trace.npz")
ep, st, xb, q, act, rnd = (t[k] for k in ["episode", "step", "x_before", "q", "action", "random"])
print(f"call {call} kind {res['kind']} score {res['score']} median {res['median']} max {res['max']} "
      f"finished {res['finished_level']}  rows {len(ep)}")

rows = sorted(res["episodes"], key=lambda r: r["max_x"])
print("\nepisodes sorted by max_x:")
for r in rows:
    print(f"  ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']}")

pol = ~rnd
print("\npolicy action histogram:", {NAMES[a]: c for a, c in sorted(Counter(act[pol].tolist()).items())})
# action by x bin (policy only)
bins = np.arange(0, 3400, 200)
print("\npolicy action share by x bin (cols: " + " ".join(f"{n:>5s}" for n in NAMES) + ")")
for lo in bins:
    m = pol & (xb >= lo) & (xb < lo + 200)
    if m.sum() == 0:
        continue
    h = np.bincount(act[m], minlength=12) / m.sum()
    print(f"  x {lo:4d}-{lo + 199:4d} n={m.sum():5d} " + " ".join(f"{v:5.2f}" for v in h))

print("\ndeath / stop positions:")
for end in ("died", "time_limit", "flag"):
    xs = sorted(r["max_x"] for r in res["episodes"] if r["end"] == end)
    print(f"  {end}: {xs}")

if detail:
    for r in rows:
        if r["end"] == "flag":
            continue
        e = r["episode"]
        idx = np.flatnonzero(ep == e)
        last = idx[-14:]
        print(f"\n== ep {e} end {r['end']} max_x {r['max_x']} ==")
        for i in last:
            order = np.argsort(-q[i])
            top = " ".join(f"{NAMES[a]}:{q[i, a]:.3f}" for a in order[:4])
            print(f"   step {st[i]:4d} x {xb[i]:4d} act {NAMES[act[i]]:6s}{'*' if rnd[i] else ' '} | {top}")
