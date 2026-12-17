"""Analysis only: effect of adding c to W9[R, 335] on top of a given network, on recorded pipe states (by Mario height)
and on normal (high-Q) decisions. Prints action mixes; the choice of c is made by hand."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


basepath = sys.argv[1]
cs = [float(v) for v in sys.argv[2].split(",")]
unit = int(sys.argv[3]) if len(sys.argv) > 3 else 335
act = int(sys.argv[4]) if len(sys.argv) > 4 else 1
w0 = dict(np.load("base.npz"))
wb = dict(np.load(basepath))
data = []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    data.append((t, F, ok))
for c in cs:
    w = dict((k, v.copy()) for k, v in wb.items())
    w["9.weight"][act, unit] += np.float32(c)
    cnt = dict()
    changed, total = 0, 0
    for t, F, ok in data:
        Q, H = head(w, F)
        Qb, _ = head(wb, F)
        Q0, _ = head(w0, F)
        x = t["x_before"]
        hi = ok & (Q0.max(1) >= 15)
        changed += int((Q[hi].argmax(1) != Qb[hi].argmax(1)).sum())
        total += int(hi.sum())
        sel = ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)
        for i in np.flatnonzero(sel):
            p = t["picture"][i]
            pl = pipe_left(p)
            if pl is None or pl < 10:
                continue
            mr = mario_low(p, pl - 7, pl - 2)
            if mr is None:
                continue
            g = "ground" if mr >= 68 else "64-68" if mr >= 64 else "56-64" if mr >= 56 else "<56"
            a = int(Q[i].argmax())
            key = (g, "A-held" if a in (2, 4, 5, 7, 9) else "release")
            cnt[key] = cnt.get(key, 0) + 1
    parts = []
    for g in ("ground", "64-68", "56-64", "<56"):
        h = cnt.get((g, "A-held"), 0)
        rl = cnt.get((g, "release"), 0)
        parts.append(f"{g}: release {rl}/{h + rl} ({rl / max(1, h + rl):.0%})")
    print(f"c={c:5.3f} | " + " | ".join(parts) + f" | high-Q changed vs given net: {changed}/{total}")
