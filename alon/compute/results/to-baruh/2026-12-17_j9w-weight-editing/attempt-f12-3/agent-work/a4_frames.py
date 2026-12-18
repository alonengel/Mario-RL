"""Save a montage of the pictures of one episode: a4_frames.py CALL EP FIRST_ROW COUNT OUT.png [cols] [scale]
FIRST_ROW is the index inside the episode (negative = from the end)."""
import sys
import numpy as np
from lib import load_call, episodes, ACT
from png import write_png, montage

call, ep, first, count, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 3
tr, res = load_call(call)
sl = dict(episodes(tr))[ep]
x, a, rnd, q, pic = tr["x_before"][sl], tr["action"][sl], tr["random"][sl], tr["q"][sl], tr["picture"][sl]
n = len(x)
if first < 0:
    first = max(0, n + first)
idx = list(range(first, min(n, first + count)))
write_png(out, montage([pic[i] for i in idx], cols=cols, scale=scale))
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for i in idx:
    order = np.argsort(-q[i])
    print(f"{i:4d} x={int(x[i]):4d} act={ACT[a[i]]:6s}{'*' if rnd[i] else ' '} best={ACT[order[0]]}:{q[i][order[0]]:.2f} 2nd={ACT[order[1]]}:{q[i][order[1]]:.2f} 3rd={ACT[order[2]]}:{q[i][order[2]]:.2f}  maxR={q[i][1:5].max():.2f}")
