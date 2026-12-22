import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
w = dict(np.load("base.npz"))
S, valid = stacks(t)
# check reconstruction: recompute q and compare with the trace
q, h = run(w, S)
err = np.abs(q - t["q"]).max(1)
print("reconstruction: valid frac", valid.mean(), "max err on valid", err[valid].max(), "on invalid", err[~valid].max() if (~valid).any() else None)
F = feats(w, S)   # (N,64,7,8)
np.save("work/F000.npy", F.astype(np.float32))
print("F shape", F.shape, "mean", F.mean(), "frac>0", (F>0).mean())
has = L["has_m"] & valid
desc = has & (L["dr"]>0); asc = has & (L["dr"]<0); flat_air = has & (L["dr"]==0) & L["air"]; ground = has & L["ground"] & (L["dr"]==0)
msum = F.sum(axis=(2,3))  # (N,64)
print("ch | mean map-sum: desc asc flat_air ground | frac>0.5: desc asc flat ground")
for k in range(64):
    a = msum[:,k]
    print(f"{k:2d} | {a[desc].mean():7.2f} {a[asc].mean():7.2f} {a[flat_air].mean():7.2f} {a[ground].mean():7.2f} | {(a[desc]>0.5).mean():.2f} {(a[asc]>0.5).mean():.2f} {(a[flat_air]>0.5).mean():.2f} {(a[ground]>0.5).mean():.2f}")
