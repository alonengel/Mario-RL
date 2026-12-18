"""For every decision where A was actually played while a 'pitpress' unit fired: where was Mario relative to the pit
edge and did a jump start? (statistics from a recorded call)"""
import sys
import numpy as np
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
units = np.load(f"work/units_{call}.npy", allow_pickle=True)
ep, step, x, act, rnd, pic, hid = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture", "hidden"))
pp = np.array([u[0] == "pitpress" for u in units])
edges = {1104: "pit1", 1376: "pit2", 2448: "pit3"}
rows = []
for i in np.flatnonzero((hid[:, :len(units)][:, pp] > 0).any(axis=1)):
    if i + 1 >= len(ep) or ep[i + 1] != ep[i]:
        continue
    r0 = np.nonzero(pic[i] == 3)[0]; r1 = np.nonzero(pic[i + 1] == 3)[0]
    if not len(r0) or not len(r1):
        continue
    edge = min(edges, key=lambda e: abs(e - x[i]))
    jumped = r1.max() < r0.max()
    rows.append((edges[edge], int(x[i]) - edge, int(act[i]), bool(rnd[i]), bool(jumped), int(ep[i]), int(step[i])))
for name in ("pit1", "pit2", "pit3"):
    sel = [r for r in rows if r[0] == name]
    print(name, "pitpress events", len(sel))
    for dx in sorted({r[1] for r in sel}):
        s = [r for r in sel if r[1] == dx]
        print(f"   x - edge = {dx:4d} (centre {dx+8:+d}): n {len(s)}, A played {sum(r[2] for r in s)}, jump started {sum(r[4] for r in s)}"
              f"   {[(r[5], r[6]) for r in s if r[2] and not r[4]][:4]}")
