"""Small facts for the report: original weight values of the proposed edits, E2 changed rows in MID/LOW,
and unit 122/15 activity outside the first-Goomba region."""
from fg import *  # noqa

t, res, w = load_all()
W9 = w["9.weight"]
print("W9[R+A+B,122] =", float(W9[4, 122]), "-> E2 new", float(W9[4, 122] - 0.18), "| row-4 mean|.| =",
      float(np.abs(W9[4]).mean()), "| col-122:", np.round(W9[:, 122], 3).tolist())
print("W9[A-actions,139] =", {NAMES[k]: round(float(W9[k, 139]), 3) for k in (2, 4, 5, 7, 9)}, "-> each -0.35")
print("W9 col 15:", np.round(W9[:, 15], 3).tolist())
H = t["hidden"].astype(np.float64)
x, q = t["x_before"], t["q"]
for u in (122, 15, 139, 432):
    for lo, hi in [(0, 150), (150, 345), (345, 600), (600, 760), (760, 1000), (1000, 3300)]:
        s = (x >= lo) & (x < hi)
        print(f"  unit {u} x[{lo},{hi}) frac active {np.mean(H[s, u] > 0):.3f}  mean {H[s, u].mean():.2f}  max {H[s, u].max():.1f}")
# E2 changed rows below Qmax 50
rows, feat = cached_features(0)
F = feat.astype(np.float32)
h0 = np.maximum(F @ w["7.weight"].T + w["7.bias"], 0)
q0 = h0 @ W9.T + w["9.bias"]
W9b = W9.copy()
W9b[4, 122] -= 0.18
q1 = h0 @ W9b.T + w["9.bias"]
ch = np.flatnonzero(q0.argmax(1) != q1.argmax(1))
pos = {}
for e in range(30):
    for p, i in enumerate(ep_rows(t, e)):
        pos[i] = p
print("E2 changed rows (all):")
for j in ch:
    i = rows[j]
    print(f"  e{t['episode'][i]} p{pos[i]} x{x[i]} Qmax {q0[j].max():6.1f} {SHORT[q0[j].argmax()]}->{SHORT[q1[j].argmax()]}"
          f" rnd={bool(t['random'][i])}")
