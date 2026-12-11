import numpy as np, sys, json
call = sys.argv[1]
t = dict(np.load(f"log/calls/{call}/trace.npz")); r = json.load(open(f"log/calls/{call}/result.json"))
ep = t["episode"]; x = t["x_before"]; a = t["action"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
same = np.r_[False, ep[1:] == ep[:-1]]
blocked = same & np.r_[False, x[1:] == x[:-1]]
print("blocked decisions total:", blocked.sum(), "of", len(x))
for e in range(30):
    m = blocked & (ep == e)
    if m.sum() > 5:
        xs, cnt = np.unique(x[m], return_counts=True)
        top = sorted(zip(cnt, xs), reverse=True)[:3]
        print(f"ep {e:2d}: blocked {m.sum():4d} decisions; top x: {[(int(b), int(c)) for c, b in top]}; frac action1 when blocked {a[m].mean():.2f}; mean dq {dq[m].mean():+.2f}")
