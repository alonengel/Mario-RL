import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=int(sys.argv[1])
T=Trace(call)
base=dict(np.load("base.npz")); W9=base["9.weight"]; b9=base["9.bias"]
# natural (base-network) Q from recorded hidden: zero the new units' contribution
def natq(i):
    h=T.h[i].copy()
    return h@W9.T+b9   # base W9: spare units had tiny columns; their activation now differs, remove
spare=[177,374]
for ep,x0 in [(3,723),(15,722),(24,722),(2,721),(2,898),(18,898),(5,723),(4,723)]:
    m=(T.ep==ep)&(np.abs(T.x.astype(int)-x0)<=1)&(T.h[:,177]>2)
    idx=np.flatnonzero(m)
    h=T.h[idx].copy(); h[:,spare]=0
    qn=h@W9.T+b9
    c=qn[:,4]-qn[:,3]
    print(f"ep {ep} x={x0} n={len(idx)} natural Q4-Q3 mean {c.mean():.1f} sd {c.std():.1f} min {c.min():.1f} max {c.max():.1f} | h349 mean {T.h[idx,349].mean():.1f} sd {T.h[idx,349].std():.1f} | h432 {T.h[idx,432].mean():.1f} h322 {T.h[idx,322].mean():.1f} h148 {T.h[idx,148].mean():.1f} h137 {T.h[idx,137].mean():.1f} h463 {T.h[idx,463].mean():.1f} h367 {T.h[idx,367].mean():.1f}")
    print("    first 30 natural contrast:", c[:30])
    print("    first 30 h349:", T.h[idx[:30],349])
