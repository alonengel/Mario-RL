import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from sim import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base = load()
w = circuit_doom(circuit_wall2(load()))
ww = circuit_wall2(load())
o = compare(0, w, verbose=False); ow = compare(0, ww, verbose=False)
T=o["T"]; idx=o["full"]; a0=o["a0"]; a1=o["a1"]; aw=ow["a1"]; V=o["V"]; q0=o["q0"]; q1=o["q1"]
print("decisions changed by doom circuit on top of wall circuit:", int((a1!=aw).sum()))
for j in np.flatnonzero(a1!=aw):
    i=idx[j]; print(f"  ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} base {a0[j]} wall {aw[j]} -> {a1[j]}  natural Q4-Q3 {q0[j,4]-q0[j,3]:.1f}  gateunits {o['h1'][j,149]:.1f} {o['h1'][j,16]:.1f}")
def seq(ep, s0, s1):
    sel=[j for j in range(len(idx)) if T.ep[idx[j]]==ep and s0<=T.st[idx[j]]<=s1]
    print(f"ep {ep} {s0}-{s1} x {T.x[idx[sel[0]]]}..{T.x[idx[sel[-1]]]}  old: "+"".join(f"{a:x}" for a in a0[sel])+"  new: "+"".join(f"{a:x}" for a in a1[sel]))
for ep,s0,s1 in [(0,40,49),(7,26,33),(8,37,44),(11,32,39),(16,43,50),(27,37,44),(29,34,40)]:
    seq(ep,s0,s1)
