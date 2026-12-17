import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


wpath = sys.argv[1]
w = dict(np.load(wpath))
names = ["ground 68-72", "rows 64-68", "rows 56-64", "rows <56"]
groups = dict((n, []) for n in names)
for call in ("001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    x = t["x_before"]
    sel = ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)
    for i in np.flatnonzero(sel):
        p = t["picture"][i]
        pl = pipe_left(p)
        if pl is None or pl < 10:
            continue
        mr = mario_low(p, pl - 7, pl - 2)
        if mr is None:
            continue
        if mr >= 68:
            g = names[0]
        elif mr >= 64:
            g = names[1]
        elif mr >= 56:
            g = names[2]
        else:
            g = names[3]
        groups[g].append(Q[i])
for g in names:
    qs = np.array(groups[g])
    holdbest = qs[:, [2, 4]].max(1)
    parts = []
    for a in (0, 1, 3, 6, 8, 10, 11, 5):
        parts.append(f"{NAMES[a]}={np.median(holdbest - qs[:, a]):5.2f}")
    print(f"{g:13s} n={len(qs):4d} median (best of RA/RAB) minus action: " + " ".join(parts))
