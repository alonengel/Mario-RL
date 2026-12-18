import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(2); Y=np.load("work/y_002.npy"); r=Y[:,0]
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
F=np.load("work/feats_002.npy").astype(np.float32)
p122=F@W7[122]+b7[122]; p432=F@W7[432]+b7[432]; p322=F@W7[322]+b7[322]; p349=F@W7[349]+b7[349]
# goomba-2 zone deaths (groups B, C) and passes: x 600..712
print("step x act r | V  Q4-Q3 | pre322 pre349 pre122 pre432")
for ep in (21,26,6,22,14,25,27, 3,5,9,11):
    rows=np.flatnonzero((T.ep==ep)&(T.x>=625)&(T.x<=715))
    rows=rows[:12]
    e=T.result['episodes'][ep]
    print(f"ep {ep} max {e['max_x']}")
    for i in rows:
        print(f"   {T.st[i]:4d} {T.x[i]:4d} a{T.a[i]:<2d}{'*' if T.rnd[i] else ' '} r{r[i]:3d} | {T.q[i].max():6.1f} {T.q[i,4]-T.q[i,3]:5.1f} | {p322[i]:6.1f} {p349[i]:6.1f} {p122[i]:6.1f} {p432[i]:6.1f}")
