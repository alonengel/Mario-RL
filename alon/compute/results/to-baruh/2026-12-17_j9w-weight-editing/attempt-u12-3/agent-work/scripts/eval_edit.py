"""Offline effect of a candidate on call-000 recorded states, by sub-situation and by A-button consequence.
python eval_edit.py CAND.npz [--list]
Uses exact float32 hidden (low-regime/hidden_exact.npz) when Linear 7 is unchanged, else cached features + new W7.
A-consequence uses the recorded previous action as the A state (valid until the trajectory diverges)."""
import sys

import numpy as np

from common import NAMES, ROOT, cached_features, load_trace, load_weights

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
PH = {0: "G", 1: "U", 2: "D", 3: "apx", 4: "?"}


def hidden_for(w, base):
    z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
    rows, h = z["rows"], z["h"].astype(np.float64)
    if all((w[k] == base[k]).all() for k in ("7.weight", "7.bias")):
        return rows, h, h
    r2, f = cached_features(0)
    assert (r2 == rows).all()
    f = f.astype(np.float32)
    hb = np.maximum(f @ base["7.weight"].T + base["7.bias"], 0).astype(np.float64)
    hc = np.maximum(f @ w["7.weight"].T + w["7.bias"], 0).astype(np.float64)
    # keep exact base hidden where the unit's incoming weights are unchanged
    same = np.all(w["7.weight"] == base["7.weight"], axis=1) & (w["7.bias"] == base["7.bias"])
    hc[:, same] = h[:, same]
    return rows, h, hc


def main():
    w = load_weights(sys.argv[1])
    base = load_weights(ROOT / "base.npz")
    rows, hb, hc = hidden_for(w, base)
    t, _ = load_trace(0)
    sub = np.load(ROOT / "work/analysis/low-regime/sub.npy", allow_pickle=True)
    phase = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    qb = hb @ base["9.weight"].T.astype(np.float64) + base["9.bias"]
    qc = hc @ w["9.weight"].T.astype(np.float64) + w["9.bias"]
    ab, ac = qb.argmax(1), qc.argmax(1)
    qmax = qb.max(1)
    ep, act, x = t["episode"], t["action"], t["x_before"]
    prevA = np.array([bool(HAS_A[act[r - 1]]) if r > 0 and ep[r - 1] == ep[r] else False for r in rows])
    ch = ab != ac
    reg = np.where(qmax <= 5, "LOW", np.where(qmax <= 50, "MID", "HIGH"))
    print(f"changed {ch.sum()}/{len(rows)}:", {g: f"{int((ch & (reg == g)).sum())}/{int((reg == g).sum())}" for g in ("LOW", "MID", "HIGH")})
    # LOW coverage by sub-situation: what does the new policy choose?
    s = sub[rows]
    for name in ("pipe", "edge", "retreat-move", "death", "other"):
        m = (reg == "LOW") & (s == name)
        if m.any():
            hist = np.bincount(ac[m], minlength=12)
            top = np.argsort(-hist)[:4]
            marg = np.sort(qc[m], 1)
            gap = (marg[:, -1] - marg[:, -2])
            print(f"  LOW {name:12s} n={m.sum():5d} new: " + ", ".join(f"{NAMES[a]} {hist[a]}" for a in top if hist[a])
                  + f" | median top-2 margin {np.median(gap):.2f}")
    # A-consequences of changes outside LOW
    cats = {}
    for j in np.flatnonzero(ch & (reg != "LOW")):
        o, n = ab[j], ac[j]
        if prevA[j] and not HAS_A[o] and HAS_A[n]:
            k = "RELEASE REMOVED (A held, base released, new holds)"
        elif prevA[j] and HAS_A[o] and not HAS_A[n]:
            k = "release added (A held, new releases)"
        elif not prevA[j] and not HAS_A[o] and HAS_A[n]:
            k = "press added (A free, new presses)"
        elif not prevA[j] and HAS_A[o] and not HAS_A[n]:
            k = "PRESS REMOVED (A free, base pressed, new does not)"
        else:
            k = "same A state, different direction/B"
        key = f"{reg[j]:4s} {k}"
        cats.setdefault(key, []).append(j)
    for k in sorted(cats):
        js = cats[k]
        print(f"  {len(js):4d}  {k}")
        if "--list" in sys.argv:
            for j in js:
                r = rows[j]
                print(f"        ep {ep[r]:2d} x {x[r]:4d} ph {PH[int(phase[r])]:3s} {NAMES[ab[j]]:6s}->{NAMES[ac[j]]:6s} "
                      f"Qmax {qmax[j]:5.1f} old gap {qb[j, ab[j]] - qb[j, ac[j]]:5.2f}")


if __name__ == "__main__":
    main()
