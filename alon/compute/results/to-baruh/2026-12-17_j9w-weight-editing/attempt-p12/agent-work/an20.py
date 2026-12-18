import numpy as np, sys, json
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); w = dict(np.load("base.npz"))
X = np.load("work/X_000.npy"); L = np.load("work/loc_000.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]
q, h, pre = head(w, X)
res = json.load(open("log/calls/000/result.json"))["episodes"]
died1 = {r["episode"] for r in res if r["max_x"] < 330}
live = np.flatnonzero((h > 0).mean(0) > 0)
for x0 in (242, 254, 266):
    rows = []
    for e in range(30):
        m = np.flatnonzero((ep == e) & (np.abs(x - x0) <= 6))
        if len(m) == 0: continue
        i = m[0]
        rows.append((e in died1, e, i))
    D = np.array([h[i] for d, e, i in rows if d]); S = np.array([h[i] for d, e, i in rows if not d])
    print(f"x~{x0}: died n={len(D)} survived n={len(S)}; Mario row (jump tpl) died: {[int(L['jrow'][i]) for d, e, i in rows if d]} survived: {[int(L['jrow'][i]) for d, e, i in rows if not d][:12]}")
    diff = D.mean(0) - S.mean(0)
    sep = diff / (0.5 * (D.std(0) + S.std(0)) + 0.5)
    o = np.argsort(-np.abs(sep))[:10]
    for u in o:
        print(f"   u{u:3d} died mean {D[:, u].mean():6.1f} [{D[:, u].min():5.1f},{D[:, u].max():5.1f}]  survived mean {S[:, u].mean():6.1f} [{S[:, u].min():5.1f},{S[:, u].max():5.1f}]")
