"""List decisions of all games inside an x window: python work/window.py CALL X0 X1 [eps...]"""
import sys
import numpy as np
from analyze import load, mario_pos, feats
t, r = load(sys.argv[1])
x0, x1 = int(sys.argv[2]), int(sys.argv[3])
eps = [int(a) for a in sys.argv[4:]] or sorted(set(t["episode"].tolist()))
for ep in eps:
    idx = np.nonzero((t["episode"] == ep) & (t["x_before"] >= x0) & (t["x_before"] <= x1))[0]
    if len(idx) == 0:
        continue
    print(f"--- ep {ep}")
    for i in idx:
        p = mario_pos(t["picture"][i]); pic = t["picture"][i]
        en = [(int(a), int(b)) for a, b in zip(*np.nonzero(pic == 2))]
        h = t["hidden"][i]
        print(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d} a{t['action'][i]}{'*' if t['random'][i] else ' '} mario {str(p):9s} "
              + f"{feats(t, i):28s} en {en}")
