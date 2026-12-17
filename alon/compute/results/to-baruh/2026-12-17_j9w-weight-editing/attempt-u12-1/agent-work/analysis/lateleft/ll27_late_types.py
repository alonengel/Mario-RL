"""Late-level left decisions by type (step-2 greedy, non-random rows, calls 0-3):
  pipe4-cross  898-990 (on/over pipe 4 and its descent)
  pit1-apex    990-1112, Mario not falling into the pit
  pit1-dead    Mario already falling into pit 1 (feet > 74 or not found after x 1110, or step-2 Q max < 20)
  block        1140-1290
  pit2         1290-1440
  pair         1440-1560 (Goomba pair after pit 2)
  far          >= 1560
Per type and call: count, air/ground/?, lead median, replacement holds A (share), top replacements.
Usage: python work/analysis/lateleft/ll27_late_types.py"""
import numpy as np
from lllib import load, LEFT, NONLEFT, NAMES, HOLDS_A, left_lead

TYPES = ["pipe4-cross", "pit1-apex", "pit1-dead", "block", "pit2", "pair", "far"]


def ltype(x, feet, qmax):
    if 898 <= x < 990:
        return "pipe4-cross"
    if 990 <= x < 1140:
        if qmax < 20 or feet > 74 or (feet < 0 and x >= 1110):
            return "pit1-dead"
        return "pit1-apex"
    if 1140 <= x < 1290:
        return "block"
    if 1290 <= x < 1440:
        return "pit2"
    if 1440 <= x < 1560:
        return "pair"
    if x >= 1560:
        return "far"
    return None


print(f"{'type':12s} | " + " | ".join(f"call {c}: n air gnd ? lead50 replA top" for c in (0, 1, 2, 3)))
rows_out = {t: [] for t in TYPES}
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, rows, q2 = d["tr"], d["z"], d["rows"], d["q2"]
    g = q2.argmax(1)
    sel = np.flatnonzero(np.isin(g, LEFT) & ~tr["random"][rows])
    acc = {t: [] for t in TYPES}
    for p in sel:
        i = rows[p]
        t = ltype(tr["x_before"][i], int(z["mario_row_bottom"][i]), float(q2[p].max()))
        if t is None:
            continue
        repl = NONLEFT[int(np.argmax(q2[p][NONLEFT]))]
        gs = "G" if z["on_ground"][i] else ("A" if z["airborne"][i] else "?")
        acc[t].append((gs, left_lead(q2[p]), repl))
    for t in TYPES:
        rows_out[t].append(acc[t])
for t in TYPES:
    s = []
    for c in range(4):
        a = rows_out[t][c]
        if not a:
            s.append(f"{0:3d}" + " " * 33)
            continue
        n = len(a)
        nair = sum(1 for v in a if v[0] == "A")
        ngnd = sum(1 for v in a if v[0] == "G")
        nq = n - nair - ngnd
        lead = np.median([v[1] for v in a])
        ra = sum(1 for v in a if HOLDS_A[v[2]]) / n
        cnt = {}
        for v in a:
            cnt[NAMES[v[2]]] = cnt.get(NAMES[v[2]], 0) + 1
        top = max(cnt.items(), key=lambda kv: kv[1])[0]
        s.append(f"{n:3d} {nair:3d} {ngnd:3d} {nq:2d} {lead:5.2f} {ra:4.2f} {top:>5s}")
    print(f"{t:12s} | " + " | ".join(s))
