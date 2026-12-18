import sys, numpy as np
sys.path.insert(0, "work")
from lib import *
call, ep, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
T = Trace(call)
rows = np.flatnonzero(T.ep == ep)
if start < 0: sel = rows[start:][::stride][:count] if False else rows[len(rows)+start:len(rows)+start+count*stride:stride]
else: sel = rows[start:start+count*stride:stride]
pics = [T.pic[i] for i in sel]
labels = [f"{T.st[i]} x{T.x[i]} a{T.a[i]}" + ("*" if T.rnd[i] else "") for i in sel]
out = f"work/v_{call}_{ep}_{start}.png"
montage(pics, labels, cols=8, scale=2, path=out)
print(out)
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for i in sel:
    print(T.st[i], T.x[i], T.a[i], int(T.rnd[i]), T.q[i])
