"""Are there hidden units specific to 'Goomba close BEHIND Mario' or 'Goomba ahead on open ground'?
Rows of calls 000 + 001 (exact hidden). Goomba offsets from loc_CALL.npz (Goomba x - Mario x; ground Goombas only).
Contrasts (matched by place and Mario state):
  A. pipe-3/4 base, Mario standing (G, x within 4 of 722/898): Goomba behind in [-40,-5] vs no Goomba in [-80, 60]
  B. open ground x 640-712 (between pipes 2 and 3) + x 780-880 (between 3 and 4), Mario standing:
     Goomba ahead in [5, 45] vs no Goomba in [-60, 100]
  C. same places, Mario airborne (U/D): Goomba ahead in [-5, 45] (under / ahead) vs none
  D. anywhere x >= 150 (all Goombas), standing: Goomba behind in [-40,-5] vs none; Goomba ahead [5,45] vs none
For each unit: mean activation in both groups, fraction > 1, and a rank AUC (prob. a random row of group 1 has a higher
activation than one of group 2). Only units with a mean > 1 in some group are listed."""
import numpy as np

from p3c import HERE, load_trace, exact_hidden


def offsets(t, L):
    x = t["x_before"].astype(float)
    off = L["gx"] - x[:, None]
    beh = np.where(np.isfinite(off) & (off < 0), off, -np.inf).max(1)
    ahd = np.where(np.isfinite(off) & (off >= 0), off, np.inf).min(1)
    return beh, ahd, off


def auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    allv = np.r_[a, b]
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    order = np.argsort(allv)
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    ra = r[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


H, X, PH, BEH, AHD, CALL, EP = [], [], [], [], [], [], []
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    L = np.load(HERE / f"loc_{call:03d}.npz")
    P = np.load(HERE / f"lab_{call:03d}.npz")
    beh, ahd, _ = offsets(t, L)
    H.append(h)
    X.append(t["x_before"][rows])
    PH.append(P["phase"][rows])
    BEH.append(beh[rows])
    AHD.append(ahd[rows])
    CALL.append(np.full(len(rows), call))
    EP.append(t["episode"][rows])
H = np.concatenate(H).astype(np.float64)
X, PH, BEH, AHD, CALL, EP = map(np.concatenate, (X, PH, BEH, AHD, CALL, EP))
np.savez(HERE / "goomba_rel.npz", x=X, ph=PH, beh=BEH, ahd=AHD, call=CALL, ep=EP)
G = PH == 0
AIR = (PH == 1) | (PH == 2)
none = (BEH < -80) & (AHD > 60)
base = G & ((np.abs(X - 722) <= 4) | (np.abs(X - 898) <= 4))
openx = ((X >= 640) & (X <= 712)) | ((X >= 780) & (X <= 880))
none_open = (BEH < -60) & (AHD > 100)
tests = {
    "A base: behind[-40,-5] vs none": (base & (BEH >= -40) & (BEH <= -5), base & none),
    "B open G: ahead[5,45] vs none": (openx & G & (AHD >= 5) & (AHD <= 45), openx & G & none_open),
    "C open air: ahead[-5..45] vs none": (openx & AIR & (((AHD >= 0) & (AHD <= 45)) | (BEH >= -5)), openx & AIR & none_open),
    "D1 all G x>=150: behind[-40,-5] vs none": ((X >= 150) & G & (BEH >= -40) & (BEH <= -5) & (AHD > 60), (X >= 150) & G & none),
    "D2 all G x>=150: ahead[5,45] vs none": ((X >= 150) & G & (AHD >= 5) & (AHD <= 45) & (BEH < -60), (X >= 150) & G & none),
}
for name, (g1, g2) in tests.items():
    print(f"\n=== {name}: n1 {g1.sum()} (eps {len(np.unique(EP[g1] + 100 * CALL[g1]))}), n2 {g2.sum()}")
    m1, m2 = H[g1].mean(0), H[g2].mean(0)
    cand = np.flatnonzero((m1 > 1) | (m2 > 1))
    res = []
    for u in cand:
        res.append((auc(H[g1, u], H[g2, u]), u))
    res.sort(reverse=True)
    show = res[:8] + [r for r in res[-4:] if r not in res[:8]]
    for a, u in show:
        print(f"  u{u:<4d} mean {m1[u]:6.2f} vs {m2[u]:6.2f}  frac>1 {(H[g1, u] > 1).mean():.2f} vs {(H[g2, u] > 1).mean():.2f}  AUC {a:.2f}")
