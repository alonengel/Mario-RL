import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left
def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)
just, stand, air = [], [], []
Hs = []
for call in sys.argv[1:]:
    t, r = load_trace(call)
    w = dict(np.load("base.npz"))
    F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    ep, x = t["episode"], t["x_before"]
    hgt = {}
    for i in np.flatnonzero(ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)):
        p = t["picture"][i]; pl = pipe_left(p)
        if pl is None or pl < 10: continue
        mr = mario_low(p, pl - 7, pl - 2)
        if mr is not None: hgt[i] = mr
    for i, h in hgt.items():
        prev = [hgt.get(i - k) if (i - k) in hgt and ep[i - k] == ep[i] else None for k in (1, 2, 3)]
        if h >= 68:
            if prev[0] is not None and prev[0] < 66: just.append(H[i])
            elif all(p_ is not None and p_ >= 68 for p_ in prev): stand.append(H[i])
        elif h < 64: air.append(H[i])
just, stand, air = np.array(just), np.array(stand), np.array(air)
print("just landed", len(just), "standing (3 prev on ground)", len(stand), "air", len(air))
mj, ms, ma = just.mean(0), stand.mean(0), air.mean(0)
d = mj - ms
for u in np.argsort(-np.abs(d))[:15]:
    lo_s, hi_s = np.percentile(stand[:, u], [5, 95]); lo_j, hi_j = np.percentile(just[:, u], [5, 95])
    print(f"u{u:3d} just={mj[u]:6.2f} [{lo_j:5.1f},{hi_j:5.1f}]  stand={ms[u]:6.2f} [{lo_s:5.1f},{hi_s:5.1f}]  air={ma[u]:6.2f}")
