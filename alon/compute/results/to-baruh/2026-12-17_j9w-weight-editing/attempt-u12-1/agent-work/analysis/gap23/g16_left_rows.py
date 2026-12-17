"""Where does try2 choose a Left action, and how does unit 329 (pipe-1/2 scene unit) look there?
Exact try2 Q and pre-activations (g12 cache), calls 0-3, non-random valid rows with max Q >= 5 (playing).
Per x zone: number of try2-greedy-Left rows (air / ground), and the distribution of h329 there. Also the APEX23 rows
where try2 brakes. Then: units that are active beyond pipe 3 (x >= 736) at try2-greedy-Left rows but silent before
x 736 (a possible 'veto left late' gate), ranked by coverage.
Usage: python work/analysis/gap23/g16_left_rows.py"""
import numpy as np
from g23lib import load, HERE, HOLDS_L

A = dict(np.load(HERE / "apex_sets.npz"))
ZONES = [(0, 200), (200, 420), (420, 586), (586, 641), (641, 736), (736, 900), (900, 1150), (1150, 1300), (1300, 1450), (1450, 5000)]
allpre, allleft, allx, allair, allapex, allplay = [], [], [], [], [], []
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, pre, q = c["rows"], c["pre"], c["q"]
    g = q.argmax(1)
    play = (q.max(1) >= 5) & ~tr["random"][rows]
    allpre.append(pre)
    allleft.append(HOLDS_L[g])
    allx.append(tr["x_before"][rows])
    allair.append(z["airborne"][rows].astype(bool))
    allapex.append(A[f"apex_{call}"][rows])
    allplay.append(play)
pre = np.concatenate(allpre)
left = np.concatenate(allleft)
x = np.concatenate(allx)
air = np.concatenate(allair)
apex = np.concatenate(allapex)
play = np.concatenate(allplay)
h329 = np.maximum(pre[:, 329], 0)
print("zone        | try2 Left rows (air/gnd) | h329 at those rows: p5 / median / p95 | all play rows h329 p95")
for lo, hi in ZONES:
    m = play & (x >= lo) & (x < hi)
    ml = m & left
    if ml.any():
        hv = h329[ml]
        print(f"{lo:4d}-{hi:4d}  | {ml.sum():5d} ({(ml & air).sum():4d}/{(ml & ~air).sum():4d}) | {np.quantile(hv, .05):6.2f} {np.median(hv):6.2f} "
              f"{np.quantile(hv, .95):6.2f} | {np.quantile(h329[m], .95):6.2f}")
ma = play & apex & left
print(f"APEX23 brake rows (try2 Left): {ma.sum()}, h329 min {h329[ma].min():.2f} p10 {np.quantile(h329[ma], .1):.2f} median {np.median(h329[ma]):.2f}")
print("  h329 values at those rows (sorted):", np.round(np.sort(h329[ma]), 1).tolist())

# late-veto gate search: units active at try2-Left play rows with x >= 736 but silent before 736
late = play & left & (x >= 736)
early = (x < 736)
print(f"\ntry2 Left play rows at x >= 736: {late.sum()}")
cands = []
for u in range(512):
    h = np.maximum(pre[:, u], 0)
    if h.max() <= 0:
        continue
    T = h[early].max()  # threshold = the unit's maximum anywhere before x 736 (all rows, all calls)
    cov = (h[late] > T).mean()
    cands.append((cov, u, T))
cands.sort(reverse=True)
print("units with the best coverage of late Left rows above their own maximum before x 736:")
for cov, u, T in cands[:10]:
    print(f"  unit {u}: max before 736 = {T:.2f}; covers {cov:.1%} of late try2-Left rows")
