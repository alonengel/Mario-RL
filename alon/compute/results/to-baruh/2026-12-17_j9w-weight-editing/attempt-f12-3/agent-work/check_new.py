"""Offline check: which recorded choices of a call change between the network that made the trace and a new one.
check_new.py CALL NEW.npz"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, head, ACT

call, new = int(sys.argv[1]), load_w(sys.argv[2])
old = load_w(f"log/calls/{call:03d}/weights.npz")
tr, res = load_call(call)
idx, st = stacks(tr)
f = feats(new, st).astype(np.float64)
keys = ("7.weight", "7.bias", "9.weight", "9.bias")
q1, _ = head({k: new[k].astype(np.float64) for k in keys}, f)
q0, _ = head({k: old[k].astype(np.float64) for k in keys}, f)
print("check: recomputed old Q vs recorded, max abs diff", float(np.abs(q0 - tr["q"][idx]).max()))
x, ep = tr["x_before"][idx].astype(int), tr["episode"][idx]
b0, b1 = q0.argmax(1), q1.argmax(1)
ch = b0 != b1
print("changed choices:", int(ch.sum()), "of", len(b0), "| states with any Q change > 0.01:", int((np.abs(q1 - q0).max(1) > 0.01).sum()))
edges = [0, 100, 200, 313, 400, 500, 596, 645, 700, 730, 900, 1090, 1160, 1330, 1460, 9000]
print("changed by x bin", edges, ":", np.histogram(x[ch], bins=edges)[0])
pairs = {}
for o, n_, xx, e in zip(b0[ch], b1[ch], x[ch], ep[ch]):
    pairs.setdefault((ACT[o], ACT[n_]), []).append((int(e), int(xx)))
for k, v in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
    print(f"  {k[0]:6s} -> {k[1]:6s}: {len(v):3d}  (episode, x): {v[:14]}")
