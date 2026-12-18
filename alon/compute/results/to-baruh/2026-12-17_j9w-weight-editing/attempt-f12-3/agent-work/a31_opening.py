"""Opening of the level: take-offs and landings before the first goomba, per episode.
Height from the pictures (top non-sky row in columns 35-43; 67-68 = standing).  a31_opening.py CALL [X0 X1]"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, episodes, ACT

call = int(sys.argv[1])
x0 = int(sys.argv[2]) if len(sys.argv) > 2 else 100
x1 = int(sys.argv[3]) if len(sys.argv) > 3 else 320
tr, res = load_call(call)
w = load_w()
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
idx, st = stacks(tr)
x = tr["x_before"][idx].astype(int)
sel = (x >= x0) & (x <= x1)
f = feats(w, st[sel]).astype(np.float64)
sig = f @ (W7[349] + W7[322]) + b7[349] + b7[322]
pic = st[sel][:, 3].astype(int)
band = pic[:, 30:72, 35:44]
odd = (np.abs(band - 137) > 10) & (band < 181)
top = np.where(odd.any(2).any(1), odd.any(2).argmax(1) + 30, -1)
ep, a, rnd, q = tr["episode"][idx][sel], tr["action"][idx][sel], tr["random"][idx][sel], tr["q"][idx][sel].astype(np.float64)
xs = x[sel]
A, N = [2, 4, 5, 7, 9], [0, 1, 3, 6, 8, 10, 11]
mA = q[:, A].max(1) - q[:, N].max(1)
mx = {r["episode"]: r["max_x"] for r in res["episodes"]}
print("x:action:row:[A-margin]:sigma   (row 67-68 = on the ground, 71 = Mario left of the tracked columns)")
for e in sorted(set(ep.tolist())):
    k = np.flatnonzero(ep == e)
    tag = "DIES" if mx[e] < x1 + 15 else "ok  "
    print(f"ep {e:2d} {tag}: " + " ".join(f"{xs[i]}:{ACT[a[i]]}{'*' if rnd[i] else ''}:r{top[i]}:[{mA[i]:+.1f}]:{sig[i]:.0f}" for i in k))
