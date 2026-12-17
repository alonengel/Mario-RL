"""Mario's feet row and GROUND/UP/DOWN phase for every picture of a call, reusing the jump-phase locator
(work/analysis/jump-phase/locate.py functions evidence/window_scores/viterbi and its call-000 panorama statistics
pano_med.npy / pano_iqr.npy; read only) with the scroll from s1_scroll.py. Phase rules copied from jump-phase/labels.py.
Saves loc_CCC.npz: y (feet row), top, conf, phase (0 G 1 U 2 D 3 APEX 4 UNSURE), land, m, S.
usage: python s2_locate.py CALL"""
import importlib.util
import sys

sys.dont_write_bytecode = True  # do not leave .pyc files in the jump-phase folder (read-only for this analyst)

import numpy as np  # noqa: E402

from lz_common import HERE, ROOT, load_trace

spec = importlib.util.spec_from_file_location("jp_locate", ROOT / "work/analysis/jump-phase/locate.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
spec2 = importlib.util.spec_from_file_location("jp_labels", ROOT / "work/analysis/jump-phase/labels.py")
LB = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(LB)

call = int(sys.argv[1])
t, _ = load_trace(call)
ep = t["episode"]
pics = t["picture"]
x = t["x_before"].astype(int)
z = np.load(HERE / f"scroll_{call:03d}.npz")
S, m = z["S"], z["m"]
med = np.load(ROOT / "work/analysis/jump-phase/pano_med.npy")
iqr = np.load(ROOT / "work/analysis/jump-phase/pano_iqr.npy")
n = len(ep)
ys = np.arange(L.YMIN, L.YMAX + 1)
Wall = np.zeros((n, len(ys)), np.float32)
E_all = np.zeros((n, 84), np.float32)
for i in range(n):
    prevs = [(pics[i - k], S[i] - S[i - k]) for k in (1, 2) if i - k >= 0 and ep[i - k] == ep[i]]
    E, e, lo, hi = L.evidence(pics[i], S[i], m[i], med, iqr, prevs)
    E_all[i] = E
    Wall[i], _ = L.window_scores(E)
y_dp = np.zeros(n, int)
for e_ in np.unique(ep):
    rr = np.flatnonzero(ep == e_)
    y_dp[rr] = ys[L.viterbi(Wall[rr])]
y = np.zeros(n, np.float32)
top = np.zeros(n, np.float32)
conf = np.zeros(n, np.float32)
for i in range(n):
    E = E_all[i]
    b = y_dp[i]
    conf[i] = Wall[i, b - L.YMIN] / 25.0
    r0, r1 = max(L.R0, b - L.H + 1 - 2), min(83, b + 2)
    seg = E[r0:r1 + 1]
    sig = np.flatnonzero(seg > max(3.0, 0.2 * seg.max())) + r0 if seg.max() > 0 else np.array([], int)
    if len(sig):
        y[i], top[i] = sig.max(), sig.min()
    else:
        y[i], top[i] = b, b - L.H + 1

# ---- phase labels (rules of jump-phase/labels.py) ----
f = y.astype(int)
c = (f + top) / 2.0
sup = LB.support_map(f, ep, x)
phase = np.full(n, 4, int)
first = np.r_[True, ep[1:] != ep[:-1]]
for k in range(n):
    if first[k]:
        continue
    levels = {72} | {Lv for Lv, lo, hi in sup if lo <= x[k] <= hi}
    d1 = c[k] - c[k - 1]
    k2 = k - 2 if k >= 2 and ep[k - 2] == ep[k] else k - 1
    d2 = c[k] - c[k2]
    if abs(f[k] - f[k - 1]) > 10 or (conf[k] < 1.5 and f[k] < 82):
        continue
    df, dt = f[k] - f[k - 1], top[k] - top[k - 1]
    g = any((Lv - 1 <= f[k] <= Lv + 1 and df >= -1) or
            (Lv - 3 <= f[k] <= Lv + 1 and abs(df) <= 2 and abs(dt) <= 1) or
            (Lv - 3 <= f[k] <= Lv - 2 and Lv - 7 <= top[k] <= Lv - 4 and df >= 0 and dt >= 0) for Lv in levels)
    if g:
        phase[k] = 0
    elif f[k] >= 82:
        phase[k] = 2
    elif d1 <= -0.75 or (abs(d1) < 0.75 and d2 <= -1.0):
        phase[k] = 1
    elif d1 >= 0.75 or (abs(d1) < 0.75 and d2 >= 1.0):
        phase[k] = 2
    else:
        phase[k] = 0 if any(Lv - 3 <= f[k] <= Lv + 1 for Lv in levels) else 3
nxt_same = np.r_[ep[1:] == ep[:-1], False]
land = np.zeros(n, bool)
land[:-1] = (phase[:-1] == 2) & (phase[1:] == 0) & nxt_same[:-1]
np.savez(HERE / f"loc_{call:03d}.npz", y=y, top=top, conf=conf, phase=phase, land=land, m=m, S=S)
print("support levels:", sorted(sup))
print("phase counts", np.bincount(phase, minlength=5))
print("conf percentiles 1/5/50", np.percentile(conf, [1, 5, 50]).round(2))
