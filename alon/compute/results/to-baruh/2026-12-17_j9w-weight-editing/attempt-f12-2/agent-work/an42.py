import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
# where would E = ReLU(pre122 - pre432 - theta) fire, and what would +k*E on Q4 change?
theta=float(sys.argv[1]); k=float(sys.argv[2])
for call in (0,2,4):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    p122=F@W7[122]+b7[122]; p432=F@W7[432]+b7[432]
    E=np.maximum(p122-p432-theta,0); E[~T.full]=0
    q=T.q.copy(); a0=q.argmax(1); q[:,4]+=k*E; a1=q.argmax(1)
    ch=np.flatnonzero((a0!=a1))
    print(f"call {call}: E>0 in {int((E>0).sum())} states; changed decisions {len(ch)}")
    for i in ch:
        e=T.ep[i]; died=(T.last[e]-i)<=3
        print(f"   ep {e} st {T.st[i]} x {T.x[i]} r {r[i]} {a0[i]}->{a1[i]} E {E[i]:.1f} p122 {p122[i]:.1f} p432 {p432[i]:.1f} V {T.q[i].max():.0f} {'(dies within 3)' if died else ''}")
