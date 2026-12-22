import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
call = sys.argv[1]; x0 = int(sys.argv[2]); x1 = int(sys.argv[3])
t, r = load(call); L = labels(t)
q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
for e in range(30):
    idx = np.flatnonzero((ep==e)&(x>=x0)&(x<=x1))
    if len(idx)==0: continue
    print(f"ep{e:2d} [{r['episodes'][e]['max_x']:4d} {r['episodes'][e]['end'][:4]}] " + " ".join(f"{x[i]}:{ACT[act[i]]}{'*' if t['random'][i] else ''}@{L['mr'][i]}({q[i,A].max()-q[i,NA].max():+.1f})" for i in idx[:40]))
