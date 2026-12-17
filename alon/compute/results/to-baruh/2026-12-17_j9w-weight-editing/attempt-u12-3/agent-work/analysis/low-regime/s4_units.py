"""Task 2a: which hidden units dominate the low regime; activation per regime and sub-situation."""
import numpy as np

from lr_common import HERE, NAMES, basic, regime, situations

d = basic()
g = np.load(HERE / "geometry.npz")
h, qmax, x = d["h"], d["qmax"], d["x"]
reg = regime(qmax)
lab, pipe_name = situations(d)
mx = g["mx"]
low = reg == "low"
# split retreat into: at left edge (Mario's screen x <= 8 px) vs elsewhere
edge = (mx <= 8)
sub = lab.copy()
sub[(lab == "retreat") & edge] = "edge"
sub[(lab == "retreat") & ~edge] = "retreat-move"
SUBS = ["pipe", "edge", "retreat-move", "death", "other"]
print("low rows per refined sub-situation:", {s: int(np.sum(low & (sub == s))) for s in SUBS})
print("retreat rows without mx estimate:", int(np.sum(low & (lab == 'retreat') & np.isnan(mx))))
np.save(HERE / "sub.npy", sub.astype(str))

W9, b9 = d["w"]["9.weight"].astype(np.float64), d["w"]["9.bias"].astype(np.float64)
m = W9.mean(0)
# rank units by mean activation in the low regime
mean_low = h[low].mean(0)
mean_high = h[reg == "high"].mean(0)
order = np.argsort(-mean_low)
print("\nTop units by mean activation in LOW rows (mean low / freq low | mean high / freq high | value weight m_u | centered W9 for R+B, R+A+B, A, L+A+B, up)")
for u in order[:24]:
    c = W9[:, u] - W9[:, u].mean()
    print(f"  u{u:3d}: low {mean_low[u]:6.2f} ({(h[low, u] > 0).mean():.2f}) | high {mean_high[u]:6.2f} ({(h[reg == 'high', u] > 0).mean():.2f}) | m {m[u]:6.3f} | "
          f"R+B {c[3]:5.2f} R+A+B {c[4]:5.2f} A {c[5]:5.2f} L+A+B {c[9]:5.2f} up {c[11]:5.2f}")

UNITS = [129, 432, 463, 335, 137, 322, 349, 244, 379, 367, 148, 446]
print("\nMean activation (fraction active) per regime / low sub-situation for the named units")
cols = [("all-low", low), ("mid", reg == "mid"), ("high", reg == "high")] + [(s, low & (sub == s)) for s in SUBS]
print("unit  " + " ".join(f"{c[0]:>14s}" for c in cols))
for u in UNITS:
    print(f"u{u:3d}  " + " ".join(f"{h[s, u].mean():7.2f}({(h[s, u] > 0).mean():4.2f})" for _, s in cols))
print("rows  " + " ".join(f"{s.sum():14d}" for _, s in cols))

# contribution of each named unit to the low-regime Q (relative to the mean over actions) for key actions
print("\nMean contribution h_u*(W9[a,u]-mean_a W9[:,u]) in LOW rows, for actions R+B, R+A+B, A, L+A+B, up")
tot = np.zeros(12)
for u in UNITS:
    c = W9[:, u] - W9[:, u].mean()
    contrib = h[low, u].mean() * c
    tot += contrib
    print(f"  u{u:3d}: " + " ".join(f"{NAMES[a]}={contrib[a]:6.3f}" for a in (3, 4, 5, 9, 11)))
print("  sum : " + " ".join(f"{NAMES[a]}={tot[a]:6.3f}" for a in (3, 4, 5, 9, 11)))
allc = (h[low] @ (W9 - W9.mean(0)).T).mean(0)
print("  all units: " + " ".join(f"{NAMES[a]}={allc[a]:6.3f}" for a in range(12)))
bc = b9 - b9.mean()
print("  bias (centered): " + " ".join(f"{NAMES[a]}={bc[a]:6.3f}" for a in range(12)))
