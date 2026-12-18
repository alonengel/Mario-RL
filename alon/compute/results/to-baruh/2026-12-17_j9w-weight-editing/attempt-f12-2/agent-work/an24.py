import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=int(sys.argv[1]); ep=int(sys.argv[2]); s0=int(sys.argv[3]); s1=int(sys.argv[4])
T=Trace(call)
F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32).reshape(-1,64,7,7)
feats=[(63,6,3),(46,6,3),(40,6,3),(15,6,3),(54,6,3),(54,6,4),(26,6,4),(63,6,2),(46,6,2),(40,6,2),(38,6,3),(4,6,4),(56,6,2),(4,6,3),(38,6,2)]
print("step    x  a | "+" ".join(f"{ch}.{r}{c}".rjust(6) for ch,r,c in feats))
for i in np.flatnonzero((T.ep==ep)&(T.st>=s0)&(T.st<=s1)):
    if not T.full[i]: continue
    print(f"{T.st[i]:4d} {T.x[i]:4d} a{T.a[i]:<2d}{'*' if T.rnd[i] else ' '}| "+" ".join(f"{F[i,ch,r,c]:6.2f}" for ch,r,c in feats))
