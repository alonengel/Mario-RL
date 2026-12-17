"""Offline effect of hand edits (applied on top of the step-1 network work/try1.npz) on the recorded states of calls
000 and 001. Exact float32 hidden (Linear 7 is unchanged by these edits): call 000 from low-regime/hidden_exact.npz,
call 001 from hidden_exact_001.npz here. Reference = the step-1 network (try1) on the same states.
usage: python s20_eval.py EDITNAME [--list]
Reports argmax changes by regime (recorded-state Qmax under try1: LOW <= 5, MID 5-50, HIGH > 50), A-button
consequences (previous recorded action as A state; valid until the trajectories diverge), every changed row with
Qmax > 50, and the new choice at the critical late-zone decisions of this report."""
import sys

import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace, load_weights, ep_rows

EDITS = {
    # name: list of (array, row(action), col(unit), delta)
    "A_u349": [("9.weight", 4, 349, +0.25)],
    "B_u447": [("9.weight", 4, 447, +0.06)],
    "C_u367RB": [("9.weight", 3, 367, +0.56)],
    "D_u463": [("9.weight", 4, 463, +0.15)],
    "E_u137": [("9.weight", 4, 137, +0.10)],
}
CRIT = [  # (call, ep, pos, what is needed)
    (1, 15, 118, "hold (A-action) instead of the 'up' cut"),
    (1, 15, 124, "not L (R+A+B)"), (1, 15, 125, "not L"), (1, 15, 126, "not L"), (1, 15, 127, "not L"),
    (1, 20, 105, "not L"), (1, 20, 107, "not L"), (1, 20, 111, "not L"),
    (1, 8, 176, "hold instead of R+B cut"), (1, 10, 208, "hold instead of R+B cut"), (1, 4, 203, "hold instead of R+B cut"),
    (1, 26, 180, "release (non-A)"), (1, 26, 181, "release (non-A)"), (1, 4, 208, "release (non-A)"),
    (1, 3, 185, "press (A-action)"), (1, 28, 116, "press"), (1, 12, 241, "press"),
    (1, 9, 119, "R+B cut (survivor-like)"), (1, 24, 287, "R+B cut"), (1, 11, 361, "R+B cut"),
    (1, 21, 140, "any non-A then R+A+B"),
]


def load_call(call):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h = z["rows"], z["h"].astype(np.float64)
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, _ = exact_hidden(1)
        h = h.astype(np.float64)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    return t, rows, h, ph


def main():
    name = sys.argv[1]
    names = name.split("+")
    w1 = load_weights(ROOT / "work/try1.npz")
    W = w1["9.weight"].astype(np.float64).copy()
    B = w1["9.bias"].astype(np.float64).copy()
    W0, B0 = W.copy(), B.copy()
    for nm in names:
        for arr, a, u, d in EDITS[nm]:
            if arr == "9.weight":
                W[a, u] += d
            else:
                B[a] += d
    print(f"edit {name}: " + "; ".join(f"{arr}[{a},{u}] {W0[a, u]:+.4f} -> {W[a, u]:+.4f}" for nm in names
                                      for arr, a, u, d in EDITS[nm]))
    PH = "GUDA?"
    for call in (0, 1):
        t, rows, h, ph = load_call(call)
        q0 = h @ W0.T + B0
        q1 = h @ W.T + B
        a0, a1 = q0.argmax(1), q1.argmax(1)
        qm = q0.max(1)
        ep = t["episode"]
        prevA = np.array([r > 0 and ep[r - 1] == ep[r] and HAS_A[t["action"][r - 1]] for r in rows])
        reg = np.where(qm <= 5, "LOW", np.where(qm <= 50, "MID", "HIGH"))
        ch = a0 != a1
        print(f"\n=== call {call:03d}: changed {int(ch.sum())}/{len(rows)}  " +
              "  ".join(f"{g} {int((ch & (reg == g)).sum())}/{int((reg == g).sum())}" for g in ("LOW", "MID", "HIGH")))
        # transitions
        for g in ("LOW", "MID", "HIGH"):
            m = ch & (reg == g)
            if m.any():
                tr = {}
                for o, n_ in zip(a0[m], a1[m]):
                    k = f"{SHORT[o]}->{SHORT[n_]}"
                    tr[k] = tr.get(k, 0) + 1
                print(f"  {g} transitions: " + ", ".join(f"{k} {v}" for k, v in sorted(tr.items(), key=lambda kv: -kv[1])[:10]))
        # A consequences outside LOW
        cats = {}
        for j in np.flatnonzero(ch & (reg != "LOW")):
            o, n_ = a0[j], a1[j]
            if prevA[j] and not HAS_A[o] and HAS_A[n_]:
                k = "release removed (A held)"
            elif prevA[j] and HAS_A[o] and not HAS_A[n_]:
                k = "release added (A held)"
            elif not prevA[j] and not HAS_A[o] and HAS_A[n_]:
                k = "press added (A free)"
            elif not prevA[j] and HAS_A[o] and not HAS_A[n_]:
                k = "press removed (A free)"
            else:
                k = "same A state, other direction/B"
            key = f"{reg[j]:4s} {PH[int(ph[rows[j]])]} {k}"
            cats[key] = cats.get(key, 0) + 1
        for k in sorted(cats):
            print(f"  {cats[k]:4d}  {k}")
        mid = np.flatnonzero(ch & (reg == "MID"))
        if len(mid):
            print("  MID changes (ep:x:phase:Astate old->new): " + " ".join(
                f"{ep[rows[j]]}:{t['x_before'][rows[j]]}:{PH[int(ph[rows[j]])]}:{'H' if prevA[j] else 'F'}:"
                f"{SHORT[a0[j]]}>{SHORT[a1[j]]}" for j in mid))
        low = np.flatnonzero(ch & (reg == "LOW"))
        if len(low):
            xs, cnt = np.unique(t["x_before"][rows[low]] // 50 * 50, return_counts=True)
            print("  LOW changes by x (50-px bins): " + ", ".join(f"{a}:{b}" for a, b in zip(xs, cnt)))
        hi = np.flatnonzero(ch & (qm > 50))
        print(f"  changed rows with Qmax > 50: {len(hi)}")
        for j in hi:
            r = rows[j]
            rr = ep_rows(t, ep[r])
            p = int(np.flatnonzero(rr == r)[0])
            print(f"    ep {ep[r]:2d} pos {p:4d} x {t['x_before'][r]:4d} {PH[int(ph[r])]} A{'held' if prevA[j] else 'free'} "
                  f"{SHORT[a0[j]]:4s}->{SHORT[a1[j]]:4s} old gap {q0[j, a0[j]] - q0[j, a1[j]]:.2f} Qmax {qm[j]:.1f} "
                  f"(played {SHORT[t['action'][r]]}{'*' if t['random'][r] else ''})")
        if call == 1:
            print("  critical decisions (call 001):")
            pos_of = {r: j for j, r in enumerate(rows)}
            for c, e, p, need in CRIT:
                r = ep_rows(t, e)[p]
                j = pos_of[r]
                print(f"    ep {e:2d} pos {p:4d} x {t['x_before'][r]:4d}: {SHORT[a0[j]]:4s} -> {SHORT[a1[j]]:4s}"
                      f"{'  CHANGED' if a0[j] != a1[j] else ''}   (needed: {need})")


if __name__ == "__main__":
    main()
