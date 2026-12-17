"""Label Mario as rising / falling / ground in the open start area (x 120-235) from the pictures, then compare hidden units."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *


def mario_top(p):
    """top row of Mario in columns 35-43, rows 28-71 (sky 137; ignore bright cloud/bush pixels)."""
    p = p.astype(int)
    band = p[28:72, 35:44]
    mask = (np.abs(band - 137) > 10) & (band < 170)
    rows = np.flatnonzero(mask.sum(1) >= 2)
    return None if len(rows) == 0 else int(rows.min() + 28)


w = dict(np.load(sys.argv[1] if len(sys.argv) > 1 else "base.npz"))
lab = dict(rise=[], fall=[], ground=[])
Qs = dict(rise=[], fall=[], ground=[])
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    ep, x = t["episode"], t["x_before"]
    sel = np.flatnonzero(ok & (x >= 120) & (x <= 235))
    tops = dict((int(i), mario_top(t["picture"][i])) for i in sel)
    for i in sel:
        i = int(i)
        if tops[i] is None or (i - 1) not in tops or tops[i - 1] is None or ep[i - 1] != ep[i]:
            continue
        d = tops[i] - tops[i - 1]
        if tops[i] >= 64 and abs(d) <= 1:
            k = "ground"
        elif d <= -3 and tops[i] < 62:
            k = "rise"
        elif d >= 3 and tops[i] < 62:
            k = "fall"
        else:
            continue
        lab[k].append(H[i])
        Qs[k].append(Q[i])
for k in lab:
    lab[k] = np.array(lab[k])
    Qs[k] = np.array(Qs[k])
    print(k, len(lab[k]))
R, Fa, G = lab["rise"], lab["fall"], lab["ground"]
d = Fa.mean(0) - R.mean(0)
print("units higher when falling than rising:")
for u in np.argsort(-d)[:10]:
    print(f"  u{u:3d} fall {Fa[:, u].mean():6.2f} (p10 {np.percentile(Fa[:, u], 10):5.2f}) rise {R[:, u].mean():6.2f} (p90 {np.percentile(R[:, u], 90):5.2f}) ground {G[:, u].mean():6.2f}")
print("units higher when rising than falling:")
for u in np.argsort(d)[:10]:
    print(f"  u{u:3d} rise {R[:, u].mean():6.2f} (p10 {np.percentile(R[:, u], 10):5.2f}) fall {Fa[:, u].mean():6.2f} (p90 {np.percentile(Fa[:, u], 90):5.2f}) ground {G[:, u].mean():6.2f}")
hold = lambda q: q[:, [2, 4]].max(1) - q[:, [1, 3]].max(1)
for k in ("rise", "fall", "ground"):
    print(f"{k}: median (best RA/RAB) - (best R/RB) = {np.median(hold(Qs[k])):.2f}, frac A-action greedy = {np.isin(Qs[k].argmax(1), [2, 4, 5, 7, 9]).mean():.2f}")
np.save("work/openair_R.npy", R); np.save("work/openair_F.npy", Fa); np.save("work/openair_G.npy", G)
