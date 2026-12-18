"""Like group.py but for any place: python work/pair.py CALL X0 X1 MINCOL TAKEOFF_X0
Positions of the ground enemies (from their column changes) at Mario's first ground take-off with x >= TAKEOFF_X0."""
import sys
import numpy as np
from analyze import load, mario_pos, feats
t, r = load(sys.argv[1])
X0, X1, MINCOL, TK0 = (int(a) for a in sys.argv[2:6])
ep, act, x, pic, step = t["episode"], t["action"], t["x_before"], t["picture"], t["step"]
V = 16 / 7.0
for e in sorted(set(ep.tolist())):
    idx = np.nonzero((ep == e) & (x >= X0) & (x <= X1))[0]
    if len(idx) < 5:
        continue
    seq = []
    for i in idx:
        p = mario_pos(pic[i])
        if p is None:
            seq.append(None); continue
        wc = (x[i] + 8) // 16 - p[1]
        seq.append(sorted(int(wc + c) for c in np.nonzero(pic[i][10] == 2)[0] if wc + c >= MINCOL))
    def pos_at(k, j):
        best = None
        for a in range(1, len(idx)):
            if seq[a] is None or seq[a - 1] is None:
                continue
            A, B = seq[a], seq[a - 1]
            if len(A) > k and len(B) > k and A[k] == B[k] - 1 and len(A) >= len(B):
                cand = 16 * (A[k] + 1) - V / 2 - V * (j - a)
                if best is None or abs(j - a) < best[0]:
                    best = (abs(j - a), cand)
        return None if best is None else best[1]
    tk = None
    for j, i in enumerate(idx[:-1]):
        p, q = mario_pos(pic[i]), mario_pos(pic[idx[j + 1]])
        if x[i] >= TK0 and p and q and p[0] == 10 and q[0] == 9 and act[i] == 1:
            tk = j; break
    if tk is None:
        print(f"ep {e:2d}: no ground take-off"); continue
    i = idx[tk]
    mx = x[i] + 8
    g = [pos_at(k, tk) for k in range(len(seq[tk]) if seq[tk] else 0)]
    d = [None if v is None else float(round(v - mx, 1)) for v in g]
    hold = 1
    while tk + hold < len(idx) and act[idx[tk + hold]] == 1:
        hold += 1
    last = np.nonzero(ep == e)[0][-1]
    cols = [int(c - ((x[i] + 8) // 16)) for c in seq[tk]]
    rows = "".join(str(mario_pos(pic[k])[0]) if mario_pos(pic[k]) else "-" for k in idx[tk + 1:tk + 12])
    print(f"ep {e:2d} s{step[i]} x{x[i]} rand {int(t['random'][i])} hold {hold:2d} cd {cols} dist {d} rows {rows} [{feats(t, i)}] end x {x[last]}")
