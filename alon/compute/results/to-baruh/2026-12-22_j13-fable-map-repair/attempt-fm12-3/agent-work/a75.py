"""Does the 'low' release unit still fire when an enemy is close to the landing spot?  Pool of calls 5-7 (step 3-5 networks share unit 0).
Classes: Mario (small, cols 7-9) coming down into row 9 / touching down in row 10; split by 'enemy in rows 9-10 within 3 columns ahead'."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
rowsL, mcL, enL, lowL, c3L, bigL, qL = [], [], [], [], [], [], []
for call in (5, 6, 7):
    t, r = load_trace(call)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 450))
    for i in keep:
        st = s[i]
        pos = []
        big = False
        for f in range(4):
            ms = np.argwhere(st[f] == 3)
            if len(ms) == 0: pos = None; break
            if len(ms) > 1: big = True
            pos.append((ms[:, 0].max(), ms[0, 1]))
        if pos is None: continue
        r3, c = pos[3]
        en = [int(cc - c) for rr in (9, 10) for cc in np.flatnonzero(st[3][rr] == 2) if 0 <= cc - c <= 3]
        rowsL.append([p[0] for p in pos]); mcL.append(c); enL.append(len(en) > 0); lowL.append(t["hidden"][i, 0]); bigL.append(big); qL.append(t["q"][i])
    del s
rows = np.array(rowsL); mc = np.array(mcL); en = np.array(enL); low = np.array(lowL); big = np.array(bigL); Q = np.array(qL)
r0, r1, r2, r3 = rows.T
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
print("big Mario states:", int(big.sum()), "of", len(big))
small = ~big
for cset, cname in (((7,), "col 7"), ((8,), "col 8"), ((9,), "col 9"), ((10, 11), "cols 10-11")):
    cm = small & np.isin(mc, cset)
    for cn, m in (("coming down, row 9", cm & (r2 < r3) & (r3 == 9)), ("touching down, row 10", cm & (r2 < r3) & (r3 == 10)), ("coming down, row 8", cm & (r2 < r3) & (r3 == 8))):
        for elab, em in (("no enemy near", ~en), ("enemy within 3", en)):
            mm = m & em
            if mm.sum() < 5: continue
            g = Q[mm].argmax(1)
            print(f"{cname:11s} {cn:22s} {elab:15s} n={int(mm.sum()):4d} | low unit active {np.mean(low[mm] > 0):.2f} mean {low[mm].mean():.2f} | A greedy {np.isin(g, J).mean():.2f}")
bm = big & (r2 < r3) & (r3 >= 9)
print("big Mario coming down near ground: n", int(bm.sum()), "low active", np.mean(low[bm] > 0) if bm.sum() else None, "A greedy", np.isin(Q[bm].argmax(1), J).mean() if bm.sum() else None)
