"""How static is the observation while Mario waits at a base pushing R+A (E1)?
For base-wait rows (on ground at the base x, previous action R+A, x unchanged), measure the pixel difference between
consecutive newest pictures inside a window around Mario (rows 50..76, cols mario_col_pred-6..+6) and outside it,
and the spread of try1's hidden units / Q over the wait.
Usage: python p13_static.py CALL EP FROM TO"""
import sys
import numpy as np
from pzc import load, HERE, SHORT

call, e, lo, hi = (int(a) for a in sys.argv[1:5])
res, tr, z = load(call)
c = np.load(HERE / f"cache_{call:03d}.npz")
pos = {r: k for k, r in enumerate(c["rows"])}
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] <= hi))
prev = None
dm, do = [], []
for i in m:
    p = tr["picture"][i].astype(int)
    col = int(round(z["mario_col_pred"][i]))
    if prev is not None:
        d = np.abs(p - prev)
        win = d[50:77, max(col - 6, 0):col + 7]
        mask = np.ones_like(d, bool)
        mask[50:77, max(col - 6, 0):col + 7] = False
        dm.append(win.sum())
        do.append(d[mask].sum())
        print(f"step {tr['step'][i]} x {tr['x_before'][i]} act {SHORT[tr['action'][i]]}{'*' if tr['random'][i] else ' '}"
              f" |diff| near Mario {win.sum():5d} (max {win.max():3d}) elsewhere {d[mask].sum():6d}")
    prev = p
H = np.array([c["H_try1"][pos[i]] for i in m if i in pos], dtype=np.float32)
live = np.flatnonzero(H.max(0) > 0.5)
print("live units in the window:", len(live), "; per-unit std over the wait (top 10):")
sd = H[:, live].std(0)
o = np.argsort(-sd)[:10]
print("  " + ", ".join(f"u{live[j]} mean {H[:, live[j]].mean():.1f} sd {sd[j]:.2f}" for j in o))
