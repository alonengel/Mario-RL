import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from lib import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=1
T=Trace(call)
feats=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
w0=dict(np.load(f"log/calls/{call:03d}/weights.npz"))
w1=circuit_doom({k:v.copy() for k,v in w0.items()})
full=T.full; idx=np.flatnonzero(full)
def q(w):
    h=np.maximum(feats[full]@w["7.weight"].T+w["7.bias"],0); return h@w["9.weight"].T+w["9.bias"],h
q0,h0=q(w0); q1,h1=q(w1)
a0=q0.argmax(1); a1=q1.argmax(1); V=q0.max(1)
print("check recorded q reproduced:", np.abs(q0-T.q[full]).max())
ch=np.flatnonzero(a0!=a1)
print("decisions changed by doom circuit on step-1 trace:", len(ch), "of", len(a0))
for j in ch:
    i=idx[j]; print(f"  ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} {a0[j]} -> {a1[j]}  Q4-Q3 before {q0[j,4]-q0[j,3]:.1f}  gate units {h1[j,149]:.1f} {h1[j,16]:.1f}  topOther-Q3 {np.delete(q0[j],[3,4]).max()-q0[j,3]:.1f}")
g=(h1[:,149]-h1[:,16])/8
print("states with gate>0.05:", int((g>0.05).sum()), " gate>0.9:", int((g>0.9).sum()))
for j in np.flatnonzero(g>0.05):
    i=idx[j]
    if a0[j]==a1[j]: print(f"  (unchanged) ep {T.ep[i]} st {T.st[i]} x {T.x[i]} V {V[j]:.1f} a {a0[j]} gate {g[j]:.2f} topOther-Q3 {np.delete(q0[j],[3,4]).max()-q0[j,3]:.1f} Q4-Q3 {q0[j,4]-q0[j,3]:.1f}")
