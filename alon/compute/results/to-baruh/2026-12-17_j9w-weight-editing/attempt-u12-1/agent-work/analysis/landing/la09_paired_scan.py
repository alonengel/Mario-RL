"""Paired (within-event, same scene) landing transients of all 67 live units, by cell and by block.

For every ground-level touchdown event with valid rows at PRE (i-1), LAND (i) and POST1 (i+1) (pooled calls 0-4, not
stuck), and every jump start with valid rows at the take-off row (j, on the ground) and K1 (j+1):
  per unit, per cell / block: share of events with contribution(LAND) > contribution(POST1), median paired difference,
  and the paired difference scaled by the spread of the block over all ground rows (how big the transient is compared
  with the scene variation a fixed threshold has to cope with).
  Same for PRE vs LAND, and take-off row vs K1.
Writes out_la09_paired_scan.txt.
Usage: python work/analysis/landing/la09_paired_scan.py"""
import numpy as np

from lalib import HERE, CALLS, feats, load_weights, NETS

S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
live = np.load(HERE / "live_units.npy")
w = load_weights(NETS["try3"])
W = w["7.weight"][live].astype(np.float32).reshape(len(live), 64, 7, 7)
offs = np.cumsum([0] + [len(np.load(HERE / f"cache_{c:03d}.npz")["rows"]) for c in CALLS])
st, gl = S["set"], S["level"] == 0
nonstuck = ~S["stuck"].astype(bool)
key = {(int(c), int(e), int(s)): g for g, (c, e, s) in enumerate(zip(S["call"], S["ep"], S["step"]))}
trip = []  # (pre, land, post1)
for g in np.flatnonzero((st == sid["LAND"]) & gl & nonstuck):
    c, e, s = int(S["call"][g]), int(S["ep"][g]), int(S["step"][g])
    p, q = key.get((c, e, s - 1)), key.get((c, e, s + 1))
    if p is not None and q is not None and st[p] == sid["PRE"] and st[q] == sid["POST1"]:
        trip.append((p, g, q))
trip = np.array(trip)
pairsK = []  # (take-off row, K1)
for g in np.flatnonzero((st == sid["K1"]) & gl & nonstuck):
    c, e, s = int(S["call"][g]), int(S["ep"][g]), int(S["step"][g])
    j = key.get((c, e, s - 1))
    if j is not None and S["ft"][j] >= 69:
        pairsK.append((j, g))
pairsK = np.array(pairsK)
rng = np.random.default_rng(5)
gr = np.flatnonzero(gl & nonstuck & np.isin(st, [sid[k] for k in ("RUN", "POST1", "POST2", "LAND")]))
gr = np.sort(rng.choice(gr, min(2000, len(gr)), replace=False))
allidx = np.unique(np.concatenate([trip.ravel(), pairsK.ravel(), gr]))
pos = {g: i for i, g in enumerate(allidx)}
F = np.zeros((len(allidx), 3136), np.float32)
for ci, c in enumerate(CALLS):
    fc = feats(c)
    m = (allidx >= offs[ci]) & (allidx < offs[ci + 1])
    F[m] = fc[allidx[m] - offs[ci]]
F = F.reshape(-1, 64, 7, 7)
C = np.einsum("ncij,ucij->nuij", F, W, optimize=True)
P_, L_, Q_ = (np.array([pos[g] for g in trip[:, k]]) for k in range(3))
J_, K_ = (np.array([pos[g] for g in pairsK[:, k]]) for k in range(2))
G_ = np.array([pos[g] for g in gr])
BL = {"r5-6c1-4": (slice(5, 7), slice(1, 5)), "r5-6c2-3": (slice(5, 7), slice(2, 4)), "r4-6c1-4": (slice(4, 7), slice(1, 5)),
      "r6c2-3": (slice(6, 7), slice(2, 4)), "r5c2-3": (slice(5, 6), slice(2, 4)), "r4-5c2-3": (slice(4, 6), slice(2, 4))}
lines = [f"triplets PRE/LAND/POST1: {len(trip)}; take-off/K1 pairs: {len(pairsK)}; ground reference rows: {len(gr)}",
         "per unit and block: share(LAND > POST1) | median(LAND-POST1)/sd(ground) | share(LAND > PRE) | "
         "share(K1 < take-off) ... ranked by share(LAND > POST1)"]
res = []
for ui, u in enumerate(live):
    for bn, (rs, cs) in BL.items():
        b = C[:, ui, rs, cs].sum((1, 2))
        sd = b[G_].std() + 1e-9
        dLP = b[L_] - b[Q_]
        dLR = b[L_] - b[P_]
        dJK = b[K_] - b[J_]
        res.append((u, bn, (dLP > 0).mean(), np.median(dLP) / sd, (dLR > 0).mean(), np.median(dLR) / sd, (dJK < 0).mean(),
                    np.median(dJK) / sd))
    # best single cell for LAND > POST1 consistency
    dcell = C[L_, ui] - C[Q_, ui]
    sh = (dcell > 0).mean(0)
    i, j = np.unravel_index(np.argmax(np.abs(sh - 0.5)), sh.shape)
    res.append((u, f"cell({i},{j})", sh[i, j], np.median(dcell[:, i, j]) / (C[G_, ui, i, j].std() + 1e-9),
                ((C[L_, ui, i, j] - C[P_, ui, i, j]) > 0).mean(), 0.0, ((C[K_, ui, i, j] - C[J_, ui, i, j]) < 0).mean(), 0.0))
res.sort(key=lambda r: -abs(r[2] - 0.5))
for r in res[:40]:
    lines.append(f"  u{r[0]:3d} {r[1]:10s} LAND>POST1 {r[2]:.2f} (med/sd {r[3]:+.2f}) | LAND>PRE {r[4]:.2f} (med/sd {r[5]:+.2f}) | "
                 f"K1<takeoff {r[6]:.2f} (med/sd {r[7]:+.2f})")
lines.append("\nranked by share(LAND > PRE) (a landing peak relative to the last falling decision):")
res.sort(key=lambda r: -abs(r[4] - 0.5))
for r in res[:15]:
    lines.append(f"  u{r[0]:3d} {r[1]:10s} LAND>PRE {r[4]:.2f} (med/sd {r[5]:+.2f}) | LAND>POST1 {r[2]:.2f}")
txt = "\n".join(lines)
print(txt)
(HERE / "out_la09_paired_scan.txt").write_text(txt, encoding="utf-8")
