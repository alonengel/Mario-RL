"""Conv features (input of Linear 7) that separate rising vs falling Mario (non-stuck contexts).
Usage: python vel_features.py CALL
Per feature (c, r, col): effect size d = (mean_rise - mean_fall)/pooled std. Also per channel the effect size of
the channel's spatial SUM (position-invariant). Reports where (r, col) the strongest features sit relative to
Mario's picture position."""
import sys
import numpy as np
from common import load, base, features, obs_for, valid_rows, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
rel = z["mario_reliable"].astype(bool)
og = z["on_ground"].astype(bool)
dy = z["dy"]
normal = z["qmax"] >= 20
vr = np.zeros(len(dy), bool)
vr[valid_rows(tr)] = True
rise = np.flatnonzero(vr & rel & ~og & (dy <= -3) & normal)
fall = np.flatnonzero(vr & rel & ~og & (dy >= 3) & ~z["landing"].astype(bool) & normal)
grun = np.flatnonzero(vr & rel & og & normal & (z["dx"] >= 4))
print(len(rise), len(fall), len(grun))
F_r = features(w, obs_for(tr, rise)).astype(np.float64)
F_f = features(w, obs_for(tr, fall)).astype(np.float64)
F_g = features(w, obs_for(tr, grun)).astype(np.float64)
np.savez_compressed(HERE / "vel_features_cache.npz", rise=rise, fall=fall, grun=grun,
                    F_r=F_r.astype(np.float16), F_f=F_f.astype(np.float16), F_g=F_g.astype(np.float16))
sp = np.sqrt((F_r.var(0) + F_f.var(0)) / 2) + 1e-6
d = (F_r.mean(0) - F_f.mean(0)) / sp
o = np.argsort(-np.abs(d))
print("Strongest single features (c, row, col): d, mean rise, fall, ground-run")
for f in o[:25]:
    c, r, col = f // 49, (f % 49) // 7, f % 7
    print(f"  f {f:4d} = ch {c:2d} ({r},{col}) d {d[f]:+.2f} | {F_r[:, f].mean():6.3f} {F_f[:, f].mean():6.3f} {F_g[:, f].mean():6.3f}")
# channel sums
S_r = F_r.reshape(-1, 64, 49).sum(2)
S_f = F_f.reshape(-1, 64, 49).sum(2)
S_g = F_g.reshape(-1, 64, 49).sum(2)
spc = np.sqrt((S_r.var(0) + S_f.var(0)) / 2) + 1e-6
dc = (S_r.mean(0) - S_f.mean(0)) / spc
oc = np.argsort(-np.abs(dc))
print("Channels by effect size of their spatial sum: d, mean rise, fall, ground-run")
for c in oc[:12]:
    print(f"  ch {c:2d} d {dc[c]:+.2f} | {S_r[:, c].mean():7.3f} {S_f[:, c].mean():7.3f} {S_g[:, c].mean():7.3f}")
