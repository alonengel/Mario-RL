import sys; sys.path.insert(0,"work")
from lib import *
t, r = load("000")
x0=int(sys.argv[1]); x1=int(sys.argv[2]); eps=[int(e) for e in sys.argv[3].split(",")]
print("                 " + " ".join(f"{a:>6s}" for a in ACT))
for e in eps:
    idx = np.flatnonzero((t["episode"]==e)&(t["x_before"]>=x0)&(t["x_before"]<=x1))
    print(f"--- ep {e}")
    for i in idx[:int(sys.argv[4]) if len(sys.argv)>4 else 100]:
        q = t["q"][i]; mp = mario_pos(t["picture"][i])
        print(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d} " + " ".join(f"{v:6.2f}" for v in q-q.max()) + f"  max={q.max():6.1f} -> {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} M@{(int(mp[0]),int(mp[1])) if mp else None}")
