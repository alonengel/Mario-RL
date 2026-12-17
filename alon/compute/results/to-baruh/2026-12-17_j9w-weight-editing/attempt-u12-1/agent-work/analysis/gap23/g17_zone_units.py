"""Units that could define a 'pipe-1/2 zone' exemption: active at try2's Left choices at x 420-641 (the apex brakes
and the Left-at-take-off brakes of late long jumps) but never above a threshold beyond pipe 3 (x >= 736, all rows of
calls 0-3) - so that an exemption built on them cannot bring Left back where the lead wants to veto it.
For each live unit: T = its maximum over all rows with x >= 736; coverage of the try2-Left play rows at x 420-641,
of the APEX23 brake rows, and of the take-off brake rows (try2 Left while on the ground at x 540-590), above T.
Usage: python work/analysis/gap23/g17_zone_units.py"""
import numpy as np
from g23lib import load, HERE, HOLDS_L

A = dict(np.load(HERE / "apex_sets.npz"))
P, L, X, G, AP, PL = [], [], [], [], [], []
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, pre, q = c["rows"], c["pre"], c["q"]
    P.append(np.maximum(pre, 0))
    L.append(HOLDS_L[q.argmax(1)])
    X.append(tr["x_before"][rows])
    G.append(z["on_ground"][rows].astype(bool))
    AP.append(A[f"apex_{call}"][rows])
    PL.append((q.max(1) >= 5) & ~tr["random"][rows])
H = np.concatenate(P)
left = np.concatenate(L)
x = np.concatenate(X)
gnd = np.concatenate(G)
apex = np.concatenate(AP)
play = np.concatenate(PL)
beyond = x >= 736
zone_left = play & left & (x >= 420) & (x <= 641)
brake = play & left & apex
tko = play & left & gnd & (x >= 540) & (x <= 590)
desc = play & left & ~gnd & ~apex & (x >= 620) & (x <= 700)
print(f"rows: zone Left {zone_left.sum()}, apex brakes {brake.sum()}, take-off Left on ground x 540-590 {tko.sum()}, "
      f"other airborne Left x 620-700 (top-edge / descent brakes) {desc.sum()}")
out = []
for u in range(512):
    h = H[:, u]
    if h.max() <= 0:
        continue
    T = h[beyond].max()
    out.append((u, T, (h[zone_left] > T).mean(), (h[brake] > T).mean(), (h[tko] > T).mean() if tko.any() else np.nan,
                (h[(x < 420)] > T).mean(), (h[desc] > T).mean()))
out.sort(key=lambda r: -(r[3] + r[4] + r[6]))
print("unit | max beyond 736 | cover zone-Left | cover apex brakes | cover take-off Left | share of x<420 rows above | cover descent Left")
for r in out[:15]:
    print(f"{r[0]:4d} | {r[1]:6.2f} | {r[2]:6.1%} | {r[3]:6.1%} | {r[4]:6.1%} | {r[5]:6.1%} | {r[6]:6.1%}")
for k in np.flatnonzero(tko):
    pass
print("take-off Left rows: x, h329, top units")
for k in np.flatnonzero(tko)[:20]:
    print(f"  x {x[k]} h329 {H[k, 329]:.2f}")
