import sys; sys.path.insert(0,"work")
from lib import *
t, r = load("001")
print("STEP1 trace, ep 8, 17, 27 near the staircase-top pit")
print("                 " + " ".join(f"{a:>6s}" for a in ACT))
for e in (8,17,27):
    idx = np.flatnonzero((t["episode"]==e)&(t["x_before"]>=2425)&(t["x_before"]<=2470))
    print("--- ep", e)
    for i in idx:
        q = t["q"][i]; mp = mario_pos(t["picture"][i])
        print(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d} " + " ".join(f"{v:6.2f}" for v in q-q.max()) + f"  max={q.max():6.1f} -> {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} M@{(int(mp[0]),int(mp[1])) if mp else None}")
i = np.flatnonzero((t["episode"]==17)&(t["x_before"]>=2439))[0]
print(show_seq([t["picture"][i+k] for k in range(0,5)]))
