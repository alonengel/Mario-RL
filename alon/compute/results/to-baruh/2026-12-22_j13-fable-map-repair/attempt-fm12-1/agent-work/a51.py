import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
call = sys.argv[1]; x0, x1 = int(sys.argv[2]), int(sys.argv[3])
t, r = load(call); L = labels(t)
x = t["x_before"]; ep = t["episode"]; act = t["action"]; H = t["hidden"]; q = t["q"]
zone = (x>=x0)&(x<=x1)
print(f"call {call}: decisions spent at x {x0}-{x1} per episode:", " ".join(f"{e}:{int((zone&(ep==e)).sum())}" for e in range(30) if (zone&(ep==e)).sum()>0))
from collections import Counter
c = Counter()
first = {}
for i in np.flatnonzero(zone & L["same4"]):
    k = t["picture"][i].tobytes(); c[k] += 1; first.setdefault(k, i)
print("most common frozen pictures there:")
for k, n in c.most_common(6):
    i = first[k]; qq = q[i]; o = np.argsort(-qq)
    print(f"  n={n:4d} (first: ep{ep[i]} x={x[i]}) M@({L['mr'][i]},{L['mc'][i]}) top: " + ", ".join(f"{ACT[a]} {qq[a]-qq.max():+.2f}" for a in o[:5]) + f" | units {[(int(h), round(float(H[i,h]),1)) for h in np.flatnonzero(H[i]>0.3)][:6]}")
    print("      " + show(t["picture"][i]).split("\n")[10] + "   (row 10)   " + show(t["picture"][i]).split("\n")[9] + "   (row 9)")
