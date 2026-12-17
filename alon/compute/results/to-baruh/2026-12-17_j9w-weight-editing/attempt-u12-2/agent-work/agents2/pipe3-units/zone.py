"""List unique recorded decisions in an x window with class, height, A state and key unit activations
(current network). python zone.py XMIN XMAX [units comma list]"""
import sys

import numpy as np

from common import HAS_A, ME, NETS, SHORT, load_call, load_net, qfrom

xmin, xmax = int(sys.argv[1]), int(sys.argv[2])
units = [int(u) for u in sys.argv[3].split(",")] if len(sys.argv) > 3 else [447, 429, 153, 189, 349, 177, 137, 463, 322, 379, 102, 79]
d = np.load(ME / "unitclass.npz", allow_pickle=True)
w2 = load_net(NETS[2])
Z, X, H, C, P, K, S, E = d["Z"], d["X"], d["H"], d["C"], d["P"], d["K"], d["S"], d["EPS"]
Q = qfrom(w2, Z)
dA = Q[:, HAS_A].max(1) - Q[:, ~HAS_A].max(1)
acts = {}
for c in (0, 1, 2):
    t = load_call(c, feat=False)
    acts[c] = {(int(e), int(s)): (int(a), bool(r)) for e, s, a, r in zip(t["episode"], t["step"], t["action"], t["random"])}
m = np.flatnonzero((X >= xmin) & (X <= xmax))
order = sorted(m, key=lambda i: (C[i], X[i]))
print("cls    c ep  st    x     h pA act   dA   | " + " ".join(f"{u:5d}" for u in units))
for i in order:
    a, r = acts[int(K[i])][(int(E[i]), int(S[i]))]
    hz = np.maximum(Z[i], 0)
    print(f"{C[i]:6s} {K[i]} {E[i]:2d} {S[i]:4d} {X[i]:4d} {H[i]:5.0f} {'A' if P[i] else '-'}  {SHORT[a]:4s}{'*' if r else ' '}{dA[i]:+6.2f} | "
          + " ".join(f"{hz[u]:5.1f}" for u in units))
