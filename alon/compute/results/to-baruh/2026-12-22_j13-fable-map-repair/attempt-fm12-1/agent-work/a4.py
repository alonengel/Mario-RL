import sys; sys.path.insert(0,"work")
from lib import *
call = sys.argv[1]; eps = [int(e) for e in sys.argv[2].split(",")]; n = int(sys.argv[3]) if len(sys.argv)>3 else 10
t, r = load(call)
print("        " + " ".join(f"{a:>6s}" for a in ACT))
for e in eps:
    idx = np.flatnonzero(t["episode"]==e)[-n:]
    print(f"=== episode {e}")
    for i in idx:
        q = t["q"][i]
        mp = mario_pos(t["picture"][i])
        print(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d} " + " ".join(f"{v:6.2f}" for v in q) + f"  -> {ACT[t['action'][i]]}{'*' if t['random'][i] else ''}  M@{mp}  gap={np.sort(q)[-1]-np.sort(q)[-2]:.3f}")
