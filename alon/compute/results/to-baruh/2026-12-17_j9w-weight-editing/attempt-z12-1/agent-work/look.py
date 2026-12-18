"""Read a scoring call's trace: where games end and what the last decisions looked like.

    look.py CALL                 summary of every game
    look.py CALL EP [N] [K]      last N decisions of game EP (default 14), drawing the map at the last K (default 4)
    look.py CALL EP -x X0 X1     decisions of game EP with X0 <= x <= X1, all drawn
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SYM = np.array(list(".#eM"))
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load(call):
    folder = ROOT / "log" / "calls" / f"{int(call):03d}"
    t = np.load(folder / "trace.npz")
    res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    return {k: t[k] for k in t.files}, res


def draw(pic):
    return "\n".join("   " + "".join(SYM[row]) + f"  {i}" for i, row in enumerate(pic))


def mario_cell(pic):
    rr, cc = np.nonzero(pic == 3)
    return (int(rr.max()), int(cc[rr.argmax()])) if rr.size else None


def summary(t, res):
    print(f"score {res['score']} median {res['median']} best {res['max']} finished {res['finished_level']}")
    for e in res["episodes"]:
        m = t["episode"] == e["episode"]
        x = t["x_before"][m]
        acts = t["action"][m]
        rnd = t["random"][m]
        last = np.flatnonzero(m)[-1]
        cell = mario_cell(t["picture"][last])
        print(f"ep {e['episode']:2d} start {e['start_steps']:2d} len {e['length']:4d} max_x {e['max_x']:4d} {e['end']:10s} "
              f"last x {int(x[-1]):4d} cell {cell} last acts {[int(a) for a in acts[-6:]]} rnd {[int(b) for b in rnd[-6:]]}")
    mx = np.array([e["max_x"] for e in res["episodes"]])
    print("sorted max_x:", sorted(mx.tolist()))
    # Mario's column while he moves, and x progress per decision
    cols = [mario_cell(p) for p in t["picture"]]
    cc = np.array([c[1] if c else -1 for c in cols])
    print("Mario column counts:", {int(k): int(v) for k, v in zip(*np.unique(cc, return_counts=True))})
    print("action counts:", {NAMES[int(k)]: int(v) for k, v in zip(*np.unique(t["action"], return_counts=True))})


def episode(t, ep, n=14, k=4, xr=None):
    idx = np.flatnonzero(t["episode"] == ep)
    if xr:
        idx = idx[(t["x_before"][idx] >= xr[0]) & (t["x_before"][idx] <= xr[1])]
        k = len(idx)
    else:
        idx = idx[-n:]
    for j, i in enumerate(idx):
        q = t["q"][i]
        print(f"step {int(t['step'][i]):4d} x {int(t['x_before'][i]):4d} cell {mario_cell(t['picture'][i])} "
              f"act {NAMES[int(t['action'][i])]:6s}{' RANDOM' if t['random'][i] else ''}  q3 {q[3]:.0f} q4 {q[4]:.0f} q6 {q[6]:.0f}")
        if j >= len(idx) - k:
            print(draw(t["picture"][i]))


if __name__ == "__main__":
    a = sys.argv[1:]
    t, res = load(a[0])
    if len(a) == 1:
        summary(t, res)
    elif "-x" in a:
        i = a.index("-x")
        episode(t, int(a[1]), xr=(int(a[i + 1]), int(a[i + 2])))
    else:
        episode(t, int(a[1]), int(a[2]) if len(a) > 2 else 14, int(a[3]) if len(a) > 3 else 4)
