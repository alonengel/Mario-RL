import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from lib import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
for call in (5,2,0):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    feats=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    w0=dict(np.load(f"log/calls/{call:03d}/weights.npz"))
    for u in (7,96): assert (T.h[:,u]>0).sum()==0, u
    w1=circuit_unnoticed({k:v.copy() for k,v in w0.items()})
    full=T.full; idx=np.flatnonzero(full)
    def q(w):
        h=np.maximum(feats[full]@w["7.weight"].T+w["7.bias"],0); return h@w["9.weight"].T+w["9.bias"],h
    q0,h0=q(w0); q1,h1=q(w1); a0=q0.argmax(1); a1=q1.argmax(1)
    g=(h1[:,7]-h1[:,96])/4
    print(f"call {call}: gate>0 in {int((g>0).sum())} states, changed decisions {int((a0!=a1).sum())}")
    for j in np.flatnonzero(a0!=a1):
        i=idx[j]; e=T.ep[i]
        print(f"   ep {e} (max {T.result['episodes'][e]['max_x']}) st {T.st[i]} x {T.x[i]} r {r[i]} {a0[j]}->{a1[j]} gate {g[j]:.2f}")
