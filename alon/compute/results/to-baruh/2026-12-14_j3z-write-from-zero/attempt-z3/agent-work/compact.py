"""Compact per-decision listing: python work/compact.py CALL EP [N last decisions] """
import sys
import numpy as np
from analyze import load, mario_pos, feats
t, r = load(sys.argv[1])
ep = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
idx = np.nonzero(t["episode"] == ep)[0][-n:]
for i in idx:
    p = mario_pos(t["picture"][i])
    pic = t["picture"][i]
    en = [(int(a), int(b)) for a, b in zip(*np.nonzero(pic == 2))]
    h = t["hidden"][i]
    print(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d} a{t['action'][i]}{'*' if t['random'][i] else ' '} mario {str(p):9s} "
          + f"{feats(t, i):28s} en {en}")
