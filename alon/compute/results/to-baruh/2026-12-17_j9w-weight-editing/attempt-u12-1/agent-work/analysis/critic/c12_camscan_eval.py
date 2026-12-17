"""Evaluate the camera-offset scan (camscan_k.npz from c10) for the step-1/2 copy units (or for a candidate file).

A shifted state (scene shifted by k columns = camera -3k px, Mario at the same level x) counts only if it is plausible:
camera - 3k >= 0 and Mario's new screen x (screen x + 3k) lies within the 1st-99th percentile of the recorded screen x in
that zone (calls 1-3).
For each copy unit d:
  * target rows: unshifted, d decides try2's greedy action with the intended class change (adds A for units 0/7,
    releases A for 1/10, removes Left for 2). Under each plausible k: share where the intended class is still chosen,
    with d and without d.
  * outside rows (not in d's target zone, non-random): share and number of rows where d decides the greedy action, by
    zone and transition, per k. 'new' = d did not decide that row unshifted.
Usage: python work/analysis/critic/c12_camscan_eval.py [CAND.npz]   (default: work/try2.npz)"""
import sys

import numpy as np

from crlib import HERE, ROOT, load, load_weights, COPIES, COPY_NAME, ZNAMES, SH, HA, HL

wpath = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "work" / "try2.npz")
w = load_weights(wpath)
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
W7 = w["7.weight"].astype(np.float64)
b7 = w["7.bias"].astype(np.float64)
w2 = load_weights(ROOT / "work" / "try2.npz")
# rows of 7.* that differ from try2 must be copies of some unit's row with a bias shift: find them
changed = np.flatnonzero((w["7.weight"] != w2["7.weight"]).any(1) | (w["7.bias"] != w2["7.bias"]))
copy_src = {}
for u in changed:
    same = np.flatnonzero((w2["7.weight"] == w["7.weight"][u]).all(1))
    same = [s for s in same if s != u]
    assert same, f"row {u} is not a copy of a try2 row; cannot evaluate from cached pre-activations"
    copy_src[u] = (int(same[0]), float(w["7.bias"][u] - w2["7.bias"][same[0]]))
print(f"weights {wpath}; changed 7.* rows vs try2: " +
      ", ".join(f"{u}=copy of {s} bias{db:+.3f}" for u, (s, db) in copy_src.items()))

TARGET = {0: [(640, 735), (770, 912), (944, 1104)], 7: [(700, 770), (860, 950)], 1: [(1255, 1376)],
          2: [(1330, 1430), (1040, 1110)], 10: [(235, 275)]}
UNITS = [u for u in COPIES] + [u for u in copy_src if u not in COPIES]
D = {c: load(c) for c in (0, 1, 2, 3)}
S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (-3, -2, -1, 0, 1, 2, 3)}
call, idx = S[0]["call"], S[0]["idx"]
col = lambda key: np.concatenate([D[c][key][idx[call == c]] for c in (0, 1, 2, 3)])
x, zone, rnd = col("x_before"), col("zone"), col("random").astype(bool)
sx, cam = col("mario_screen_x"), col("camera_x")
ref = np.isin(call, [1, 2, 3])
lo_sx = np.array([np.quantile(sx[ref & (zone == z)], .01) if (ref & (zone == z)).any() else 0 for z in range(len(ZNAMES))])
hi_sx = np.array([np.quantile(sx[ref & (zone == z)], .99) if (ref & (zone == z)).any() else 999 for z in range(len(ZNAMES))])


def pre_of(k):
    p = S[k]["pre"].astype(np.float64)
    for u, (s, db) in copy_src.items():
        p[:, u] = p[:, s] + db
    return p


def q_parts(p, u):
    h = np.maximum(p, 0)
    q = h @ W9.T + b9
    q0 = q - h[:, [u]] * W9[:, u][None, :]
    return q.argmax(1), q0.argmax(1)


def intended(u, g):
    if u in COPIES:
        if u in (0, 7):
            return HA[g]
        if u in (1, 10):
            return ~HA[g]
        return ~HL[g]
    return np.ones(len(g), bool)


p0 = pre_of(0)
for u in UNITS:
    if not (W9[:, u] != 0).any():
        continue
    g, g0 = q_parts(p0, u)
    tm = np.zeros(len(x), bool)
    for lo, hi in TARGET.get(u, []):
        tm |= (x >= lo) & (x < hi)
    dec0 = g != g0
    tgt = dec0 & tm & ~rnd & intended(u, g) & ~intended(u, g0)
    out = ~tm & ~rnd
    name = COPY_NAME.get(u, f"unit {u}")
    print(f"\n===== {name}: unshifted target decisions {tgt.sum()}, outside decisions {(dec0 & out).sum()} "
          f"(by zone: " + " ".join(f"{ZNAMES[z]}:{n}" for z, n in enumerate(np.bincount(zone[dec0 & out],
                                                                                        minlength=len(ZNAMES))) if n) + ")")
    for k in (-3, -2, -1, 1, 2, 3):
        p = pre_of(k)
        ok = (cam - 3 * k >= 0) & (sx + 3 * k >= lo_sx[zone]) & (sx + 3 * k <= hi_sx[zone])
        gk, g0k = q_parts(p, u)
        dk = gk != g0k
        t = tgt & ok
        kw = (intended(u, gk) & t).sum()
        ko = (intended(u, g0k) & t).sum()
        new = dk & out & ok & ~dec0
        zc = np.bincount(zone[new], minlength=len(ZNAMES))
        trans = {}
        for i in np.flatnonzero(new):
            key = f"{SH[g0k[i]]}->{SH[gk[i]]}"
            trans[key] = trans.get(key, 0) + 1
        aflip = (new & (HA[gk] != HA[g0k])).sum()
        print(f"  k {k:+d}: plausible {ok.mean() * 100:4.0f}% | target intended kept {kw}/{t.sum()} with unit, {ko} "
              f"without | NEW outside decisions {new.sum()} (A-status flips {aflip}): "
              + " ".join(f"{ZNAMES[z]}:{n}" for z, n in enumerate(zc) if n) + " | "
              + " ".join(f"{a}:{b}" for a, b in sorted(trans.items(), key=lambda kv: -kv[1])[:5]))
