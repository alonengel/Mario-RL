"""Which hidden units mark the apex of the long running jump over pipe 2 (the place where try2 brakes with L+A / L+B)?

APEX23 rows (all calls 0-3): in a flight that started with a ground jump (feet row >= 66) at x 480-585 and that has not
touched the ground since, the airborne rows with x in [596, 640] and feet row <= 50. Recorded hidden values are used
(calls 2/3 record try2's units exactly; calls 0/1 record base/try1, whose trained units are identical to try2's).
For every live unit: activation quantiles in APEX23 and its maximum / high quantiles in the other recorded rows, overall
and in zones where Left is harmful (airborne beyond pipe 3, x >= 736; first-Goomba zone x 200-420).
Also: contribution of each unit to Q[L+A] - Q[best non-Left] at the call-2 apex rows where try2 chose a Left action.
Writes apex_sets.npz (masks per call) for later scripts.
Usage: python work/analysis/gap23/g09_apex_units.py"""
import numpy as np
from g23lib import load, HERE, SHORT, HOLDS_L, W_TRY2

rows_all = {}
H, APEX, ZONE_HARM, ZONE_G1, AIR, X, CALL, ROW = [], [], [], [], [], [], [], []
apex_masks = {}
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    ep, xb = tr["episode"], tr["x_before"]
    ft, og, js = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool)
    n = len(ep)
    apex = np.zeros(n, bool)
    for k in np.flatnonzero(js & (ft >= 66) & (xb >= 480) & (xb <= 585)):
        i = k + 1
        while i < n and ep[i] == ep[k] and not og[i]:
            if 596 <= xb[i] <= 640 and 0 <= ft[i] <= 50:
                apex[i] = True
            i += 1
    apex_masks[call] = apex
    H.append(tr["hidden"].astype(np.float32))
    APEX.append(apex)
    AIR.append(z["airborne"].astype(bool))
    ZONE_HARM.append(z["airborne"].astype(bool) & (xb >= 736))
    ZONE_G1.append((xb >= 200) & (xb <= 420))
    X.append(xb)
    CALL.append(np.full(n, call))
    ROW.append(np.arange(n))
    print(f"call {call}: APEX23 rows {apex.sum()}")
np.savez_compressed(HERE / "apex_sets.npz", **{f"apex_{c}": m for c, m in apex_masks.items()})
H = np.concatenate(H)
APEX = np.concatenate(APEX)
AIR = np.concatenate(AIR)
HARM = np.concatenate(ZONE_HARM)
G1 = np.concatenate(ZONE_G1)
X = np.concatenate(X)
CALL = np.concatenate(CALL)
live = np.flatnonzero(H.max(0) > 0)
live = np.array([u for u in live if u not in (0, 1, 2, 7, 10)])  # skip the units added in steps 1-2
other = ~APEX
print(f"live trained units: {len(live)}; APEX rows {APEX.sum()}, other rows {other.sum()}")
w = W_TRY2()
W9 = w["9.weight"]
rowsout = []
for u in live:
    a = H[APEX, u]
    o = H[other, u]
    rowsout.append((u, np.quantile(a, 0.0), np.quantile(a, 0.05), np.median(a), o.max(), np.quantile(o, 0.999),
                    H[HARM, u].max(), H[G1, u].max(), (o > np.quantile(a, 0.05)).sum()))
rowsout.sort(key=lambda r: -(r[2] - r[4]))
print("unit | APEX min p5 med | OTHER max p99.9 | HARM-air max | G1 max | #other rows above APEX p5 | W9 centred: L+A, L+B, R+A+B")
for r in rowsout[:25]:
    u = r[0]
    c = W9[:, u] - W9[:, u].mean()
    print(f"{u:4d} | {r[1]:6.2f} {r[2]:6.2f} {r[3]:6.2f} | {r[4]:6.2f} {r[5]:6.2f} | {r[6]:6.2f} | {r[7]:6.2f} | {r[8]:5d} | "
          f"{c[7]:+.3f} {c[8]:+.3f} {c[4]:+.3f}")

# contributions at call-2 apex rows where try2 chose a Left action (greedy)
res, tr, z = load(2)
apex2 = apex_masks[2]
q = tr["q"]
g = q.argmax(1)
sel = np.flatnonzero(apex2 & HOLDS_L[g] & ~tr["random"])
print(f"\ncall-2 apex rows with a greedy Left action: {len(sel)}")
h = tr["hidden"][sel].astype(np.float64)
contrib = np.zeros(512)
for k, i in enumerate(sel):
    nl = np.flatnonzero(~HOLDS_L)
    b = nl[q[i, nl].argmax()]
    a = g[i]
    contrib += h[k] * (W9[a] - W9[b])
contrib /= len(sel)
o = np.argsort(-contrib)
print("mean contribution to Q[chosen Left] - Q[best non-Left] (top 12 / bottom 6):")
print("  " + " ".join(f"{u}:{contrib[u]:+.2f}" for u in o[:12]))
print("  " + " ".join(f"{u}:{contrib[u]:+.2f}" for u in o[-6:]))
for i in sel:
    print(f"  c2 e{tr['episode'][i]} s{tr['step'][i]} x{tr['x_before'][i]} ft{z['mario_row_bottom'][i]} {SHORT[g[i]]} lead "
          f"{q[i, HOLDS_L].max() - q[i, ~HOLDS_L].max():+.2f}")
