import sys, numpy as np
sys.path.insert(0, "work")
from lib import *
# usage: call ep start count [stride] [scale] [cols] ; crops lower part of picture
call, ep, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
scale = int(sys.argv[6]) if len(sys.argv) > 6 else 4
cols = int(sys.argv[7]) if len(sys.argv) > 7 else 6
T = Trace(call)
rows = np.flatnonzero(T.ep == ep)
if start < 0: start = len(rows) + start
sel = rows[start:start+count*stride:stride]
pics = [T.pic[i][30:84] for i in sel]
labels = [f"{T.st[i]} x{T.x[i]} a{T.a[i]}" + ("*" if T.rnd[i] else "") for i in sel]
out = f"work/w_{call}_{ep}_{start}.png"
montage(pics, labels, cols=cols, scale=scale, path=out)
print(out)
