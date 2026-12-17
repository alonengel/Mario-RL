"""Part 3: which hidden units fire specifically as a pit approaches?
Rows: all rebuilt rows of call 001 + call 000 (call 0 ep 9 dropped: identical to call 1 ep 9), HIGH regime (Qmax > 50).
d1 = 1104 - x (pit 1 left edge), d2 = 1376 - x (pit 2). AHEAD = 0 <= d <= 100 for either pit. OVER = above either pit.
For every alive unit: mean activation in AHEAD vs the other HIGH rows, firing rates, rank AUC (AHEAD vs rest), and the
activation profile over x for the pit-1 approach split by Mario on the ground (G) / airborne (locator phases).
Also checks whether a unit's AHEAD response is shared by both pits (pit detector) or only pit 1 (place cell).
python work/analysis/pit1/p6_units.py"""
import numpy as np

from pitcommon import load_call
from pitcommon2 import H


def auc(pos, neg):
    allv = np.r_[pos, neg]
    ranks = np.argsort(np.argsort(allv, kind="mergesort"), kind="mergesort").astype(float)
    # average ties
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    rp = r[:len(pos)].sum()
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 - 1) / 2) / (n1 * n0)


hs, xs, qm, phs, calls, eps = [], [], [], [], [], []
for call in (1, 0):
    Hc = H(call)
    d = load_call(call)
    keep = np.ones(len(Hc["rows"]), bool)
    if call == 0:
        keep &= d["ep"][Hc["rows"]] != 9
    r = Hc["rows"][keep]
    hs.append(Hc["h"][keep])
    xs.append(d["x"][r])
    qm.append(Hc["q"][keep].max(1))
    phs.append(d["phase"][r])
    calls.append(np.full(len(r), call))
    eps.append(d["ep"][r])
h = np.concatenate(hs)
x = np.concatenate(xs)
qmax = np.concatenate(qm)
ph = np.concatenate(phs)
call = np.concatenate(calls)
ep = np.concatenate(eps)
HIGH = qmax > 50
d1, d2 = 1104 - x, 1376 - x
A1 = (d1 >= 0) & (d1 <= 100)
A2 = (d2 >= 0) & (d2 <= 100)
AHEAD = A1 | A2
OVER = ((x >= 1104) & (x <= 1135)) | ((x >= 1376) & (x <= 1423))
REST = HIGH & ~AHEAD & ~OVER
print(f"rows: HIGH {HIGH.sum()}, AHEAD&HIGH {np.sum(AHEAD & HIGH)} (pit1 {np.sum(A1 & HIGH)}, pit2 {np.sum(A2 & HIGH)}), "
      f"REST {REST.sum()}")
alive = np.flatnonzero((h > 0).any(0))
print("alive units in these rows:", len(alive))
res = []
for u in alive:
    a1 = h[A1 & HIGH, u]
    a2 = h[A2 & HIGH, u]
    rest = h[REST, u]
    res.append((u, a1.mean(), a2.mean() if len(a2) else np.nan, rest.mean(), (a1 > 0).mean(), (rest > 0).mean(),
                auc(a1, rest), auc(a2, rest) if len(a2) else np.nan))
res.sort(key=lambda t: -t[6])
print("\nunit | mean act pit1-ahead / pit2-ahead / rest(HIGH) | fire% pit1 / rest | AUC pit1>rest, pit2>rest")
for t in res[:25]:
    print(f"u{t[0]:3d} | {t[1]:5.1f} / {t[2]:5.1f} / {t[3]:5.1f} | {t[4] * 100:3.0f}% / {t[5] * 100:3.0f}% | {t[6]:.2f} {t[7]:.2f}")
print("... lowest AUC (switch off ahead of pit 1):")
for t in res[-8:]:
    print(f"u{t[0]:3d} | {t[1]:5.1f} / {t[2]:5.1f} / {t[3]:5.1f} | {t[4] * 100:3.0f}% / {t[5] * 100:3.0f}% | {t[6]:.2f} {t[7]:.2f}")

# x profile, pit 1 region, ground vs air
units = [37, 370, 382, 447, 230, 20, 298, 397, 139, 432, 349, 322, 463, 137, 148, 446, 89, 153, 429, 15]
bins = [(940, 980), (980, 1020), (1020, 1050), (1050, 1075), (1075, 1090), (1090, 1100), (1100, 1110), (1110, 1140)]
print("\nmean activation by x bin (pit 1 region, both calls), G = feet on ground, AIR = U/D/A; n per bin in header")
for lab, m in (("G", ph == "G"), ("AIR", np.isin(ph, ["U", "D", "A"]))):
    ns = [int(np.sum(m & (x >= a) & (x < b))) for a, b in bins]
    print(f"{lab:3s} bins: " + " ".join(f"{a}-{b}(n{n})" for (a, b), n in zip(bins, ns)))
    for u in units:
        vals = [h[m & (x >= a) & (x < b), u].mean() if n else np.nan for (a, b), n in zip(bins, ns)]
        print(f"   u{u:3d}: " + " ".join(f"{v:6.1f}" for v in vals))
# the same for pit 2 (shifted by 272 px)
print("\npit 2 region (bins shifted by +272 px), G vs AIR")
for lab, m in (("G", ph == "G"), ("AIR", np.isin(ph, ["U", "D", "A"]))):
    ns = [int(np.sum(m & (x >= a + 272) & (x < b + 272))) for a, b in bins]
    print(f"{lab:3s} n: {ns}")
    for u in units[:10]:
        vals = [h[m & (x >= a + 272) & (x < b + 272), u].mean() if n else np.nan for (a, b), n in zip(bins, ns)]
        print(f"   u{u:3d}: " + " ".join(f"{v:6.1f}" for v in vals))
np.savez("work/analysis/pit1/p6_rows.npz", h=h, x=x, qmax=qmax, ph=ph, call=call, ep=ep)
