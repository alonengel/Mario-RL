"""Label states where Mario stands on the lip of pipe 3 / pipe 4 (feet right on the lip in this and previous picture)."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from pipetops import lip_cols


def feet_row(p, lc):
    p = p.astype(int)
    c0, c1 = lc
    band = p[30:50, max(0, c0 - 1):min(84, c1 + 1)]
    rows = np.flatnonzero(((np.abs(band - 137) > 10) & (band < 175)).sum(1) >= 2)
    return None if len(rows) == 0 else int(rows.max() + 30)


out = []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    ep, x, a = t["episode"], t["x_before"], t["action"]
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    for i in np.flatnonzero(ok & (((x >= 718) & (x <= 772)) | ((x >= 893) & (x <= 948)))):
        if i == 0 or ep[i - 1] != ep[i]:
            continue
        p, pp = t["picture"][i], t["picture"][i - 1]
        lc, lcp = lip_cols(p), lip_cols(pp)
        if lc is None or lcp is None:
            continue
        f, fp = feet_row(p, lc), feet_row(pp, lcp)
        stand = f == 49 and fp == 49 and 0 <= x[i] - x[i - 1] <= 8
        out.append((call, int(ep[i]), int(t["step"][i]), int(x[i]), "p3" if x[i] < 800 else "p4", f, fp, stand, int(i)))
st = [o for o in out if o[7]]
print("states near a lip:", len(out), " standing on lip:", len(st))
from collections import Counter
print(Counter(o[4] for o in st))
for o in st[:40]:
    print(o[:7])
np.save("work/lip_stand.npy", np.array([(int(o[0]), o[8], 1 if o[4] == "p4" else 0, o[3]) for o in st]))
