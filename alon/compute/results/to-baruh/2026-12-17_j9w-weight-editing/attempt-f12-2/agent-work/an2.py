import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
T=Trace(0)
w=dict(np.load("base.npz"))
W9=w["9.weight"]; b9=w["9.bias"]
H=T.h
print("hidden shape",H.shape, "mean act", H.mean(), "frac active", (H>0).mean())
fa=(H>0).mean(0)
print("units never active:", int((fa==0).sum()), "active <1%:", int((fa<0.01).sum()), "active >99%:", int((fa>0.99).sum()))
print("never active idx:", np.flatnonzero(fa==0))
# check reconstruction of q
qr=H@W9.T+b9
print("q recon err (float16 hidden):", np.abs(qr-T.q).max(), np.abs(qr-T.q).mean())
V=T.q.max(1)
print("V quantiles", np.quantile(V,[0,0.05,0.1,0.25,0.5,0.75,0.9,1]))
# states categories
coll = V<6
norm = V>40
print("collapsed n", coll.sum(), "normal n", norm.sum(), "mid", ((V>=6)&(V<=40)).sum())
# per unit mean in each
mc=H[coll].mean(0); mn=H[norm].mean(0)
wm=W9.mean(0)  # mean output weight
contrib_n = mn*wm; contrib_c = mc*wm
print("sum contrib normal", contrib_n.sum(), "collapsed", contrib_c.sum())
order=np.argsort(contrib_n-contrib_c)[::-1]
print("units with biggest V contribution drop from normal to collapsed:")
for h in order[:25]:
    print(f" h{h:3d} act n {mn[h]:6.2f} c {mc[h]:6.2f} wmean {wm[h]:6.3f} dV {contrib_n[h]-contrib_c[h]:7.2f}  W9[:,h] {W9[:,h]}")
print("units with biggest V contribution rise (negative units on in collapsed):")
for h in order[-15:]:
    print(f" h{h:3d} act n {mn[h]:6.2f} c {mc[h]:6.2f} wmean {wm[h]:6.3f} dV {contrib_n[h]-contrib_c[h]:7.2f}  W9[:,h] {W9[:,h]}")
