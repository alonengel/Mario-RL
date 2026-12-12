"""Evaluate networks on the synthetic walking states: python work/synth_eval.py CALL X0 X1 net.npz [net2.npz ...] [--units a,b,c]"""
import sys
import numpy as np
import torch
sys.path.insert(0, "work")
from feats import conv_features
from shift_lib import dq_of

args = sys.argv[1:]
units = []
if "--units" in args:
    k = args.index("--units")
    units = [int(v) for v in args[k + 1].split(",")]
    args = args[:k] + args[k + 2:]
call, x0, x1 = args[0], int(args[1]), int(args[2])
nets = [dict(np.load(a)) for a in args[3:]]
S = np.load(f"work/synth_{call}.npz")
m = (S["x"] >= x0) & (S["x"] <= x1)
order = np.flatnonzero(m)
order = order[np.argsort(S["x"][order], kind="stable")]
with torch.no_grad():
    f = conv_features(nets[0], S["stacks"][order]).numpy()
res = [dq_of(w, f) for w in nets]
d9 = nets[0]["9.weight"][1] - nets[0]["9.weight"][0]
print("   x  ep col gapL | " + " ".join(f"net{k}" .rjust(7) for k in range(len(nets))) + " | " + " ".join(f"{u:5d}" for u in units))
for j, i in enumerate(order):
    print(f"{S['x'][i]:5d} {S['ep'][i]:3d} {S['col'][i]:3d} {S['gapL'][i]:4d} | " + " ".join(f"{r[0][j]:7.2f}" for r in res)
          + " | " + " ".join(f"{res[0][1][j, u] * d9[u]:5.2f}" for u in units))
