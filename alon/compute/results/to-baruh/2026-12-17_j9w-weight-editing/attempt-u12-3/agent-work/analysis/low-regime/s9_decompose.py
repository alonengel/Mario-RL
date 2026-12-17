"""Task 3: decompose Q(chosen) - Q(b) for b in {R+A+B, R+B, R+A} into bias + per-unit contributions
h_u * (W9[a,u] - W9[b,u]), per low-regime sub-situation (a = network argmax of each row; recorded hidden)."""
import numpy as np

from lr_common import HERE, NAMES, basic, regime

d = basic()
sub = np.load(HERE / "sub.npy", allow_pickle=False)
h = d["h"].astype(np.float64)
W9, b9 = d["w"]["9.weight"].astype(np.float64), d["w"]["9.bias"].astype(np.float64)
qrec = h @ W9.T + b9
print("reconstruction check |Q_rec - Q_rec'd| max %.4f, argmax agreement %.4f" % (
    np.abs(qrec - d["q"]).max(), np.mean(qrec.argmax(1) == d["q"].argmax(1))))
low = regime(d["qmax"]) == "low"
a_all = qrec.argmax(1)
SUBS = ["pipe", "edge", "retreat-move", "death", "other"]
LOWU = [129, 432, 463, 335, 137, 322, 349, 244, 379, 367, 148, 446]


def decompose(rows, b, label, k=8):
    a = a_all[rows]
    keep = a != b
    rows, a = rows[keep], a[keep]
    if len(rows) == 0:
        print(f"    vs {NAMES[b]:6s}: argmax is {NAMES[b]} in all rows")
        return
    gap = qrec[rows, a] - qrec[rows, b]
    bias = (b9[a] - b9[b]).mean()
    contrib = (h[rows] * (W9[a] - W9[b])).mean(0)  # mean over rows of per-unit contribution
    order = np.argsort(-np.abs(contrib))
    top = order[:k]
    named = contrib[LOWU].sum()
    print(f"    vs {NAMES[b]:6s}: n={len(rows):5d} ({len(rows) / (len(rows) + (~keep).sum()):.0%} of rows) gap mean {gap.mean():5.2f} "
          f"median {np.median(gap):5.2f} p10 {np.percentile(gap, 10):5.2f} p90 {np.percentile(gap, 90):5.2f} | bias {bias:+.2f} "
          f"| 12 named units {named:+.2f} | other units {contrib.sum() - named:+.2f}")
    print("        largest unit terms: " + " ".join(f"u{u}:{contrib[u]:+.2f}" for u in top))


for s in SUBS:
    rows = np.flatnonzero(low & (sub == s))
    hist = np.bincount(a_all[rows], minlength=12)
    print(f"\n== {s}: {len(rows)} low rows; argmax histogram: " + " ".join(f"{NAMES[i]}:{hist[i]}" for i in np.argsort(-hist) if hist[i]))
    # mean Q relative to max per action
    rel = (qrec[rows] - qrec[rows].max(1, keepdims=True)).mean(0)
    print("   mean Q[a]-Qmax: " + " ".join(f"{NAMES[i]}:{rel[i]:.2f}" for i in range(12)))
    print("  [all rows, a = argmax]")
    for b in (4, 3, 2):
        decompose(rows, b, s)
    for a0 in np.argsort(-hist)[:2]:
        if hist[a0] < 10:
            continue
        rr = rows[a_all[rows] == a0]
        print(f"  [rows with argmax {NAMES[a0]} (n={len(rr)})]")
        for b in (4, 3, 2):
            decompose(rr, b, s, k=6)

# per-unit totals across all low rows: which units make R+A+B lose (sum of h_u*(W9[a,u]-W9[4,u]))
rows = np.flatnonzero(low & (a_all != 4))
a = a_all[rows]
contrib = (h[rows] * (W9[a] - W9[4])).mean(0)
print("\nAll low rows (argmax != R+A+B, n=%d): mean gap %.2f = bias %.2f + units %.2f" % (
    len(rows), (qrec[rows, a] - qrec[rows, 4]).mean(), (b9[a] - b9[4]).mean(), contrib.sum()))
order = np.argsort(-contrib)
print("  units pushing AGAINST R+A+B (largest positive terms):", " ".join(f"u{u}:{contrib[u]:+.2f}" for u in order[:10]))
print("  units pushing FOR R+A+B (most negative terms):", " ".join(f"u{u}:{contrib[u]:+.2f}" for u in order[::-1][:8]))
cen = W9 - W9.mean(0)
print("\nCentered W9 rows of the low units (only differences matter):")
print("unit   " + " ".join(f"{n:>6s}" for n in NAMES))
for u in LOWU:
    print(f"u{u:3d}   " + " ".join(f"{v:6.2f}" for v in cen[:, u]))
