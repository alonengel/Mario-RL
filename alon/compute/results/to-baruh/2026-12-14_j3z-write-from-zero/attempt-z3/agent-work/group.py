"""Geometry of the 4-Goomba group near x 1930-2010 in a recorded call (statistics to understand the game).
For every game: positions of the Goombas (from the decisions at which they change map column: exact to about 2 px),
Mario's take-off, and what happened."""
import sys
import numpy as np
from analyze import load, mario_pos
t, r = load(sys.argv[1])
ep, act, x, pic, step = t["episode"], t["action"], t["x_before"], t["picture"], t["step"]
V = 16 / 7.0   # px per decision of a walking Goomba (7 decisions per cell, measured)
for e in sorted(set(ep.tolist())):
    idx = np.nonzero((ep == e) & (x >= 1840) & (x <= 2060))[0]
    if len(idx) < 5:
        continue
    # world columns of ground enemies per decision
    tracks = {}   # world col at first sight -> list of (decision index, world col)
    seq = []
    for i in idx:
        p = mario_pos(pic[i])
        if p is None:
            seq.append(None); continue
        wc = (x[i] + 8) // 16 - p[1]
        seq.append(sorted(int(wc + c) for c in np.nonzero(pic[i][10] == 2)[0]))
    # crossing events: for the k-th enemy from the left among those with world col >= 119
    def pos_at(k, j):
        """estimated centre x of enemy k (0 = leftmost of the group) at decision idx[j], from its nearest crossing"""
        best = None
        for a in range(1, len(idx)):
            if seq[a] is None or seq[a - 1] is None:
                continue
            A = [c for c in seq[a] if c >= 117]; B = [c for c in seq[a - 1] if c >= 117]
            if len(A) > k and len(B) > k and A[k] == B[k] - 1 and len(A) >= len(B):
                xc = 16 * (A[k] + 1) - V / 2       # centre at decision a (just crossed the cell border)
                cand = xc - V * (j - a)
                if best is None or abs(j - a) < best[0]:
                    best = (abs(j - a), cand)
        return None if best is None else best[1]
    # take-off: first decision with action 1 on row 10 and next row 9, x >= 1890
    tk = None
    for j, i in enumerate(idx[:-1]):
        p, q = mario_pos(pic[i]), mario_pos(pic[idx[j + 1]])
        if x[i] >= 1890 and p and q and p[0] == 10 and q[0] == 9 and act[i] == 1:
            tk = j; break
    if tk is None:
        print(f"ep {e:2d}: no ground take-off found"); continue
    i = idx[tk]
    mx = x[i] + 8
    g = [pos_at(k, tk) for k in range(4)]
    d = [None if v is None else round(v - mx, 1) for v in g]
    hold = 1
    while tk + hold < len(idx) and act[idx[tk + hold]] == 1:
        hold += 1
    last = np.nonzero(ep == e)[0][-1]
    cols = [c - ((x[i] + 8) // 16) for c in seq[tk] if c >= 117]
    print(f"ep {e:2d} take-off s{step[i]} x{x[i]} rand {int(t['random'][i])} hold {hold:2d} cd {cols} d1..d4 {d} "
          f"spacing {[None if (a is None or g[0] is None) else round(a - g[0], 1) for a in g[1:]]} end x {x[last]}")
