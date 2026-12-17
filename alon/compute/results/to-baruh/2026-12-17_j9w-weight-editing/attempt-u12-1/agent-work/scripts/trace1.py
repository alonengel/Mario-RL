"""Basic analysis of one scoring call's trace. Usage: python trace1.py CALLNUM"""
import json, sys
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
folder = f"log/calls/{call:03d}"
res = json.load(open(f"{folder}/result.json"))
t = np.load(f"{folder}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
print("rows", len(ep))
ends = {}
for r in res["episodes"]:
    e = r["episode"]
    m = ep == e
    xs = xb[m]
    # longest stretch with no new max x
    best, run, cur = -1, 0, 0
    longest = 0
    for x in xs:
        if x > best:
            best, cur = x, 0
        else:
            cur += 1
            longest = max(longest, cur)
    ends.setdefault(r["end"], []).append(r["max_x"])
    print(f"ep {e:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} "
          f"last_x {xs[-1]:4d}  longest_no_progress {longest}")
for k, v in ends.items():
    print(k, len(v), sorted(v))
print("action histogram (policy only):")
h = np.bincount(act[~rnd], minlength=12)
for i in range(12):
    print(f"  {i:2d} {names[i]:6s} {h[i]:6d} {h[i]/h.sum():.3f}")
# action distribution by x bins
bins = np.arange(0, 3400, 200)
print("policy action share by x bin (cols = actions 0..11):")
for lo in bins:
    m = (~rnd) & (xb >= lo) & (xb < lo + 200)
    if m.sum() == 0: continue
    hh = np.bincount(act[m], minlength=12) / m.sum()
    print(f"  x {lo:4d}-{lo+200:4d} n={m.sum():5d} ", hh)
