import numpy as np, sys
sys.path.insert(0, "work")
from common import *

lab = np.load("work/lip_stand.npy")   # (call, row index, is_p4, x)
w = dict(np.load("base.npz"))
Fs, Hs, keys = [], [], []
for ci, call in enumerate(("000", "001", "002")):
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Fs.append(F)
    keys.append(ok)
P4, P3, OTH = [], [], []
for ci, call in enumerate(("000", "001", "002")):
    F, ok = Fs[ci], keys[ci]
    rows4 = set(int(r) for c, r, p, x in lab if c == int(call) and p == 1)
    rows3 = set(int(r) for c, r, p, x in lab if c == int(call) and p == 0)
    for i in range(len(F)):
        if not ok[i]:
            continue
        if i in rows4:
            P4.append(F[i])
        elif i in rows3:
            P3.append(F[i])
        elif i % 3 == 0:
            OTH.append(F[i])
P4, P3, OTH = np.array(P4), np.array(P3), np.array(OTH)
print("p4-top", len(P4), "p3-top", len(P3), "other (sampled)", len(OTH))
for nm, X in (("hidden", None), ("conv", 1)):
    if X is None:
        A4, A3, AO = [np.maximum(M @ w["7.weight"].T + w["7.bias"], 0) for M in (P4, P3, OTH)]
    else:
        A4, A3, AO = P4, P3, OTH
    lo4 = np.percentile(A4, 10, axis=0)
    hi3 = np.percentile(A3, 95, axis=0)
    hio = np.percentile(AO, 99.5, axis=0)
    gap = lo4 - np.maximum(hi3, hio)
    o = np.argsort(-gap)[:8]
    print(nm, "features with p4-top p10 above p3-top p95 and other p99.5:")
    for f in o:
        print(f"   {f:4d} gap {gap[f]:7.3f} | p4 p10 {lo4[f]:6.3f} median {np.median(A4[:, f]):6.3f} | p3 p95 {hi3[f]:6.3f} | other p99.5 {hio[f]:6.3f}")
