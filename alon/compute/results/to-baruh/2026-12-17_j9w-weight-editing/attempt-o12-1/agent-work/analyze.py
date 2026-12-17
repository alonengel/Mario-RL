import numpy as np, json, sys
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
r = json.load(open(f"log/calls/{call}/result.json"))
names = ["noop","R","RA","RB","RAB","A","L","LA","LB","LAB","dn","up"]
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("rows", len(ep), "score", r["score"], "median", r["median"], "finished", r["finished_level"])
for e in r["episodes"]:
    m = ep == e["episode"]
    xs = xb[m]
    print(f"ep {e['episode']:2d} k={e['start_steps']:2d} len={e['length']:4d} max_x={e['max_x']:4d} end={e['end']:10s} last_x={xs[-1]:4d}")
# action distribution (non-random)
nr = ~rnd
cnt = np.bincount(act[nr], minlength=12)
print("greedy action counts:", " ".join(f"{n}={c}" for n, c in zip(names, cnt)))
# by x bins
bins = np.arange(0, 3300, 200)
for lo in bins:
    m = nr & (xb >= lo) & (xb < lo + 200)
    if m.sum() == 0: continue
    c = np.bincount(act[m], minlength=12)
    print(f"x {lo:4d}-{lo+200:4d} n={m.sum():5d} ", " ".join(f"{n}={c_}" for n, c_ in zip(names, c) if c_))
