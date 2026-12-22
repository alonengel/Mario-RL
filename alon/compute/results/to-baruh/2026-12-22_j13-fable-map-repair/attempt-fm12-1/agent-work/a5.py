import sys; sys.path.insert(0,"work")
from lib import *
call = sys.argv[1]; x0=int(sys.argv[2]); x1=int(sys.argv[3])
t, r = load(call)
for e in range(30):
    m = (t["episode"]==e)&(t["x_before"]>=x0)&(t["x_before"]<=x1)
    idx = np.flatnonzero(m)
    if len(idx)==0: continue
    s = []
    for i in idx:
        mp = mario_pos(t["picture"][i])
        s.append(f"{t['x_before'][i]}:{ACT[t['action'][i]]}{'*' if t['random'][i] else ''}@{mp[0] if mp else '-'}")
    print(f"ep{e:2d} end={r['episodes'][e]['end']} maxx={r['episodes'][e]['max_x']}: " + " ".join(s))
