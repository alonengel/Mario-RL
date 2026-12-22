import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load(sys.argv[1]); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
first = np.zeros(len(x), bool)
for e in range(30):
    mx = -1
    for i in np.flatnonzero(ep==e):
        if x[i] > mx: first[i] = True; mx = x[i]
print("first-pass states approaching pipe 4: x 825..905 per episode (x:action@row, * random)")
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
for e in range(30):
    idx = np.flatnonzero((ep==e)&first&(x>=825)&(x<=905))
    if len(idx)==0: continue
    print(f"ep{e:2d} [{r['episodes'][e]['max_x']:4d}] " + " ".join(f"{x[i]}:{ACT[act[i]]}{'*' if t['random'][i] else ''}@{L['mr'][i]}({q[i,A].max()-q[i,NA].max():+.1f})" for i in idx))
