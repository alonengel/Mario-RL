import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left
def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)
call = sys.argv[1]
t, r = load_trace(call)
w = dict(np.load("base.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Z = F @ w["7.weight"].T + w["7.bias"]          # pre-activations
x = t["x_before"]
g, air = [], []
for i in np.flatnonzero(ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)):
    p = t["picture"][i]; pl = pipe_left(p)
    if pl is None or pl < 10: continue
    mr = mario_low(p, pl - 7, pl - 2)
    if mr is None: continue
    (g if mr >= 68 else air).append(i)
g, air = np.array(g), np.array(air)
for combo in ([335], [463], [244], [335, 463, 244], [335, 463, 244, 322, 349], [463, 322, 349, 432]):
    s = Z[:, combo].sum(1)
    hiq = ok & (t["q"].max(1) >= 15)
    print(f"{str(combo):28s} ground pct5/50={np.percentile(s[g], [5, 50]).round(1)}  air pct50/95={np.percentile(s[air], [50, 95]).round(1)}  normal(hiQ) pct99/max={np.percentile(s[hiq], 99).round(1)}/{s[hiq].max():.1f}")
