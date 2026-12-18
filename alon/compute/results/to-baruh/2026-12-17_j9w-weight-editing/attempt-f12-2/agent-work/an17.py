import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
F=np.load("work/feats_000.npy").astype(np.float32)
def row(ep,st): return np.flatnonzero((T.ep==ep)&(T.st==st))[0]
print("feature stats: mean", F[T.full].mean(), "frac>0", (F[T.full]>0).mean(), "max", F[T.full].max())
# ground stack vs rising stack at pipe 3 base (ep 5 baseline)
g=[row(5,s) for s in (150,151,152,153,154,155)]
a=[row(5,s) for s in (160,161,162)]
fg=F[g].mean(0).reshape(64,7,7); fa=F[a].mean(0).reshape(64,7,7)
d=fa-fg
# per channel summary
order=np.argsort(-np.abs(d).reshape(64,-1).max(1))
print("channels with biggest air-ground difference at any cell:")
for ch in order[:14]:
    r,c=np.unravel_index(np.abs(d[ch]).argmax(),(7,7))
    print(f" ch {ch}: max|d| {np.abs(d[ch]).max():.2f} at (row {r}, col {c}); ground map / air map:")
    print(np.round(fg[ch],1)); print(np.round(fa[ch],1))
