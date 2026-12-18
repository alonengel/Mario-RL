import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from lib import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
for call in (5,4,2,0):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    feats=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    w0=dict(np.load(f"log/calls/{call:03d}/weights.npz"))
    for u in (7,96,276,150): assert (T.h[:,u]>0).sum()==0, u
    w1,k=circuit_unnoticed2({k:v.copy() for k,v in w0.items()})
    full=T.full; idx=np.flatnonzero(full)
    def q(w):
        h=np.maximum(feats[full]@w["7.weight"].T+w["7.bias"],0); return h@w["9.weight"].T+w["9.bias"]
    q0=q(w0); q1=q(w1); a0=q0.argmax(1); a1=q1.argmax(1)
    E=feats[full]@(W7[122]-W7[432])+b7[122]-b7[432]
    bon=q1[:,7]-q0[:,7]
    print(f"call {call}: bonus>0 in {int((bon>0.01).sum())} states, changed decisions {int((a0!=a1).sum())}")
    for j in np.flatnonzero(a0!=a1):
        i=idx[j]; e=T.ep[i]
        print(f"   ep {e} (max {T.result['episodes'][e]['max_x']}) st {T.st[i]} x {T.x[i]} r {r[i]} {a0[j]}->{a1[j]} E {E[j]:.1f} bonus {bon[j]:.1f}")
