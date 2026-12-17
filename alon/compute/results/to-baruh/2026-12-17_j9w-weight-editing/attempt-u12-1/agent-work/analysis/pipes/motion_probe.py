"""Motion probe: for rising (take-off+1..3) and falling (pre-landing) rows in front of the tall pipes, compare the
hidden activations of the real observation with those of a 'static' observation (all 4 frames = newest frame).
delta = h(real) - h(static) isolates what the 3 older frames contribute (Mario's motion). A unit that encodes
vertical motion should have delta of opposite sign (or very different size) for rising vs falling.
Usage: python motion_probe.py CALL"""
import sys
import numpy as np
from common import load, base, obs_for, valid_rows, qh, HOLDS_A, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
xb = tr["x_before"]
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
ks = K["ksince"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
rb = z["mario_row_bottom"]
vr = np.zeros(len(xb), bool)
vr[valid_rows(tr)] = True
zone = ((xb >= 650) & (xb <= 716)) | ((xb >= 826) & (xb <= 892))
low = (rb >= 55) & (rb <= 71)
rise = np.flatnonzero(vr & zone & low & (ks >= 1) & (ks <= 3) & (dy < 0))
fall = np.flatnonzero(vr & zone & low & ~og & (dy >= 2))
out = {}
for name, idx in (("rise", rise), ("fall", fall)):
    obs = obs_for(tr, idx)
    st = np.repeat(obs[:, 3:4], 4, axis=1)
    Qr, Hr = qh(w, obs)
    Qs, Hs = qh(w, st)
    out[name] = (Hr - Hs, Qr, Qs)
    apr = lambda Q: Q[:, HOLDS_A].max(1) - Q[:, ~HOLDS_A].max(1)
    print(f"{name}: {len(idx)} rows; a_pref real {apr(Qr).mean():+.2f}, static {apr(Qs).mean():+.2f}")
dr, df = out["rise"][0], out["fall"][0]
sp = np.sqrt((dr.var(0) + df.var(0)) / 2) + 1e-6
d = (dr.mean(0) - df.mean(0)) / sp
o = np.argsort(-np.abs(d))
print("units by effect size of the motion part (rise vs fall): d | mean delta rise [min,max] | fall [min,max]")
for u in o[:15]:
    print(f"  {u:4d} d {d[u]:+.2f} | {dr[:, u].mean():+6.2f} [{dr[:, u].min():+6.1f},{dr[:, u].max():+6.1f}] | "
          f"{df[:, u].mean():+6.2f} [{df[:, u].min():+6.1f},{df[:, u].max():+6.1f}]")
