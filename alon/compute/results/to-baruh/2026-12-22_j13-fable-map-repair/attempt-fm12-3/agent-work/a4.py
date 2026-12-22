import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=220, precision=3, suppress=True)
t, r = load_trace(0)
d = describe_all(t)
q = t["q"]; g = q.argmax(1)
JUMP = np.isin(g, [2, 4, 5, 7, 9]); RIGHT = np.isin(g, [1, 2, 3, 4]); LEFT = np.isin(g, [6, 7, 8, 9])
print("Mario col hist:", np.bincount(d["mc"][d["mc"] >= 0], minlength=16))
print("Mario row hist:", np.bincount(d["mr"][d["mr"] >= 0], minlength=13))
print("Mario missing:", (d["mc"] < 0).sum())
print("ground frac:", d["ground"].mean())

def tab(name, m):
    n = m.sum()
    if n == 0:
        print(f"{name:40s} n=0"); return
    print(f"{name:40s} n={n:5d} jump {JUMP[m].mean():.2f} right {RIGHT[m].mean():.2f} left {LEFT[m].mean():.2f}  greedy hist {np.bincount(g[m], minlength=12)}")

gr = d["ground"]
tab("all", np.ones(len(g), bool))
tab("ground", gr)
tab("air", ~gr & (d["mr"] >= 0))
for dx in range(1, 8):
    tab(f"ground, enemy dx={dx}", gr & (d["e_dx"] == dx))
tab("ground, no enemy<=6, no wall<=3, no pit<=3", gr & (d["e_dx"] > 6) & (d["wall_dx"] > 3) & (d["pit_dx"] > 3))
for dx in range(1, 5):
    tab(f"ground, wall dx={dx}", gr & (d["wall_dx"] == dx))
for dx in range(1, 6):
    tab(f"ground, pit dx={dx}", gr & (d["pit_dx"] == dx) & (d["mr"] == 10))
tab("air rising (dr<0)", ~gr & (d["dr"] < 0))
tab("air falling (dr>0)", ~gr & (d["dr"] > 0))
tab("air same row", ~gr & (d["dr"] == 0) & (d["mr"] >= 0))
# Was previous action a jump-press while on ground now (A held)?
pa = d["prev_action"]
pj = np.isin(pa, [2, 4, 5, 7, 9])
tab("ground, prev had A", gr & pj)
tab("ground, prev no A", gr & ~pj & (pa >= 0))
