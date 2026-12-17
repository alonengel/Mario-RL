import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


G, A = [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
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
            G.append(F[i])
        elif mr <= 66:
            A.append(F[i])
G, A = np.array(G), np.array(A)
print("ground", len(G), "air", len(A))
g5, g95 = np.percentile(G, 5, axis=0), np.percentile(G, 95, axis=0)
a5, a95 = np.percentile(A, 5, axis=0), np.percentile(A, 95, axis=0)
gap_up = g5 - a95      # feature higher on ground
gap_dn = a5 - g95      # feature higher in air
for name, gap, hi, lo in (("higher on ground", gap_up, G, A), ("higher in air", gap_dn, A, G)):
    print(name)
    for f in np.argsort(-gap)[:8]:
        c, rr, cc = f // 49, (f % 49) // 7, f % 7
        print(f"  feat {f:4d} (ch {c:2d}, row {rr}, col {cc}) gap {gap[f]:6.3f} | hi-group p5 {np.percentile(hi[:, f], 5):6.3f} median {np.median(hi[:, f]):6.3f} | lo-group median {np.median(lo[:, f]):6.3f} p95 {np.percentile(lo[:, f], 95):6.3f}")
np.save("work/G_feats.npy", G); np.save("work/A_feats.npy", A)
