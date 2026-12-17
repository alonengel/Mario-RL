import numpy as np, sys
sys.path.insert(0, "work")
from common import *

LEFT = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], bool)
for call in sys.argv[1:]:
    t, r = load_trace(call)
    x, a, rnd, q = t["x_before"], t["action"], t["random"], t["q"]
    g = ~rnd & (q.max(1) >= 15)
    print(f"call {call}: greedy high-Q decisions {g.sum()}, left {(g & LEFT[a]).sum()}")
    for lo, hi in [(0, 230), (230, 330), (330, 600), (600, 660), (660, 730), (730, 800), (800, 1000), (1000, 1140), (1140, 1440), (1440, 3200)]:
        m = g & (x >= lo) & (x < hi)
        c = np.bincount(a[m & LEFT[a]], minlength=12)
        print(f"   x {lo:4d}-{hi:4d}: n={m.sum():4d} left={int((m & LEFT[a]).sum()):3d}  L={c[6]} LA={c[7]} LB={c[8]} LAB={c[9]}")
