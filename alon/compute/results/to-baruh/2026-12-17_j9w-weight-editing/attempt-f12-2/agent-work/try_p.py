import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from lib import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
for call in (2,):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    feats=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    w0=dict(np.load(f"log/calls/{call:03d}/weights.npz"))
    w1=circuit_doom_press({k:v.copy() for k,v in w0.items()})
    full=T.full; idx=np.flatnonzero(full)
    def q(w):
        h=np.maximum(feats[full]@w["7.weight"].T+w["7.bias"],0); return h@w["9.weight"].T+w["9.bias"],h
    q0,h0=q(w0); q1,h1=q(w1); a0=q0.argmax(1); a1=q1.argmax(1); V=q0.max(1)
    S=h1[:,109]+38
    print("call",call,"states with S>38:", int((h1[:,109]>0).sum()), "changed decisions:", int((a0!=a1).sum()))
    for j in np.flatnonzero(h1[:,109]>0):
        i=idx[j]; print(f"   ep {T.ep[i]} st {T.st[i]} x {T.x[i]} r {r[i]} V {V[j]:.1f} {a0[j]}->{a1[j]} S {S[j]:.1f} Q4-Q3 {q0[j,4]-q0[j,3]:.1f} -> {q1[j,4]-q1[j,3]:.1f}")
