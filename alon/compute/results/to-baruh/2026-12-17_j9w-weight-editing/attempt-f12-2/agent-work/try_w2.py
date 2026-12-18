import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from sim import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = circuit_wall2(load())
o = compare(0, w)
T=o["T"]; idx=o["full"]; a0=o["a0"]; a1=o["a1"]; V=o["V"]; q0=o["q0"]; q1=o["q1"]
m=(V>=40)&(a0!=a1)
print("changes at V>=40:")
for j in np.flatnonzero(m)[:60]:
    i=idx[j]; print(f"  ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} {a0[j]}->{a1[j]}  h349 {T.h[i,349]:.1f} gap_old {q0[j].max()-np.sort(q0[j])[-2]:.1f}")
m=(V<6)&(a1!=3)&(a1!=4)
print("stuck states (V<6) where new action is not 3/4:", m.sum())
for j in np.flatnonzero(m)[:20]:
    i=idx[j]; print(f"  ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} {a0[j]}->{a1[j]}  h349 {T.h[i,349]:.1f} q1 {q1[j]}")
def seq(ep, s0, s1):
    sel=[j for j in range(len(idx)) if T.ep[idx[j]]==ep and s0<=T.st[idx[j]]<=s1]
    print(f"ep {ep} {s0}-{s1} x {T.x[idx[sel[0]]]}..{T.x[idx[sel[-1]]]}")
    print("   old:", "".join(f"{a:x}" for a in a0[sel]))
    print("   new:", "".join(f"{a:x}" for a in a1[sel]))
seq(5,95,165); seq(2,80,130); seq(12,70,110); seq(18,90,134); seq(19,60,82); seq(24,255,300); seq(17,240,310)
# fraction of 3 among at-base stuck states by wall
for xb in [594,722,898]:
    sel=np.array([j for j in range(len(idx)) if T.x[idx[j]]==xb and V[j]<8])
    print(f"x={xb}: n={len(sel)} new hist {np.bincount(a1[sel],minlength=12)}")
