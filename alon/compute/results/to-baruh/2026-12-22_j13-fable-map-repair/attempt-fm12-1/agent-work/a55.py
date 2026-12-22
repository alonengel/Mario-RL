import sys; sys.path.insert(0,"work")
from lib import *
for call in ("000","004","005","006","007","008"):
    t, r = load(call); x = t["x_before"]; ep = t["episode"]
    out = []
    for name, lo, hi in (("pipe1", 400, 434), ("pipe2", 560, 596), ("pipe3", 690, 724), ("pipe4", 860, 900)):
        per = np.array([((x>=lo)&(x<=hi)&(ep==e)).sum() for e in range(30)])
        reached = np.array([(x[ep==e].max() >= lo) for e in range(30)])
        out.append(f"{name}: mean {per[reached].mean():5.1f} max {per.max():4d} (>40: {(per>40).sum()})")
    print(f"call {call}: " + " | ".join(out))
