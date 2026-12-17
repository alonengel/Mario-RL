"""Statistics only. What makes the network start the useless early hops? Decompose Q[best A action] - Q[R+B] into unit
contributions h_u * (W9[a,u] - W9[RB,u]) at (H) policy hop starts (x 90-236, on ground, A released, greedy holds A)
versus (N) the non-hop ground decisions in the same stretch (greedy does not hold A). try1 network, call 0 rows
(the first-Goomba stretch is identical in calls 0 and 1).
Usage: python work/analysis/g1/g08_hop_decomp.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, try1, HA, SH  # noqa: E402

d = load_call_data(0)
w = try1()
W9 = w["9.weight"].astype(np.float64)
x = d["x_before"]
g = d["on_ground"].astype(bool)
gA = HA[d["g1"]]
base = g & (x >= 90) & (x < 236) & (d["a_held_prev"] == 0) & ~d["random"].astype(bool) & (d["Q1"].max(1) > 5)
H = base & gA
N = base & ~gA
print(f"hop starts {H.sum()}, non-hop ground decisions {N.sum()}")
RB = 3
hr = d["H1"].astype(np.float64)
# contribution to Q[RAB]-Q[RB] (the hop action is R+A+B in most cases)
c = hr * (W9[4] - W9[RB])[None, :]
tot_H = c[H].sum(1).mean() + (w["9.bias"][4] - w["9.bias"][RB])
tot_N = c[N].sum(1).mean() + (w["9.bias"][4] - w["9.bias"][RB])
print(f"mean Q[RAB]-Q[RB]: hop {tot_H:+.2f}, non-hop {tot_N:+.2f}")
diff = c[H].mean(0) - c[N].mean(0)
o = np.argsort(-np.abs(diff))
print(" unit | contrib hop | contrib non-hop | diff | act hop | act non-hop | W9[RAB]-W9[RB]")
for u in o[:20]:
    print(f" {u:4d} | {c[H, u].mean():+7.2f} | {c[N, u].mean():+7.2f} | {diff[u]:+6.2f} | {hr[H, u].mean():6.2f} | {hr[N, u].mean():6.2f} | {W9[4, u]-W9[RB, u]:+.3f}")
print("\nhop starts (ep, step, x, greedy, aPref, prev action):")
ap = d["Q1"][:, HA].max(1) - d["Q1"][:, ~HA].max(1)
for i in np.flatnonzero(H):
    print(f"  ep {d['episode'][i]:2d} s{d['step'][i]:3d} x{x[i]:4d} {SH[d['g1'][i]]:3s} aP {ap[i]:+.2f} prev {SH[d['tr']['action'][d['rows'][i]-1]] if d['rows'][i] > 0 else '-'}"
          f" a_run {d['a_run'][i]} landing {d['landing'][i]}")
