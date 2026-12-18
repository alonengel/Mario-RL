import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from sim import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = circuit_wall(load())
o = compare(0, w)
T=o["T"]; idx=o["full"]; a0=o["a0"]; a1=o["a1"]; V=o["V"]; q0=o["q0"]; q1=o["q1"]
# changed decisions in V>=40
m=(V>=40)&(a0!=a1)
print("changes at V>=40:")
for j in np.flatnonzero(m)[:60]:
    i=idx[j]; print(f"  ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} {a0[j]}->{a1[j]}  h349 {T.h[i,349]:.1f} gap_old {q0[j].max()-np.sort(q0[j])[-2]:.1f}")
# at-base sequences: new action strings
def seq(ep, s0, s1):
    sel=[j for j in range(len(idx)) if T.ep[idx[j]]==ep and s0<=T.st[idx[j]]<=s1]
    print(f"ep {ep} {s0}-{s1} x {T.x[idx[sel[0]]]}..{T.x[idx[sel[-1]]]}")
    print("   old:", "".join(f"{a:x}" for a in a0[sel]))
    print("   new:", "".join(f"{a:x}" for a in a1[sel]))
    print("   new Q4-Q3:", (q1[sel,4]-q1[sel,3])[:40])
seq(5,105,165); seq(2,84,130); seq(3,1000,1030); seq(12,80,110); seq(24,300,340); seq(18,100,134)
