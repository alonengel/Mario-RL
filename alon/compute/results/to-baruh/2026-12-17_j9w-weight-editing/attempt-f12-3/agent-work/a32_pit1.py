"""First pit: where does Mario take off after pipe 4, how long is A held, and does he pass?
Height from the pictures (row 67-68 = standing).  a32_pit1.py CALL"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, ACT

call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
idx, st = stacks(tr)
x = tr["x_before"][idx].astype(int)
sel = (x >= 955) & (x <= 1110)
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
print("x:action:row:sigma:[A-margin]")
for e in sorted(set(ep.tolist())):
    k = np.flatnonzero(ep == e)
    tag = "DIES" if mx[e] < 1160 else "ok  "
    print(f"ep {e:2d} {tag} {mx[e]:4d}: " + " ".join(f"{xs[i]}:{ACT[a[i]]}{'*' if rnd[i] else ''}:r{top[i]}:{sig[i]:.0f}:[{mA[i]:+.1f}]" for i in k))
