"""Offline evaluator for hand edits on top of the call-001 network (work/try1.npz = log/calls/001/weights.npz).
Exact float32 hidden for both calls (W7 unchanged unless an edit adds a W7 row, which is evaluated on the float16
conv-feature cache). Reference policy = try1 argmax on the same rows.

evaluate(edit, name) prints:
  - argmax changes by regime (LOW Qmax<=5, MID 5-50, HIGH >50; Qmax of the reference) for calls 000 and 001
  - A-button consequences of the changed rows (prevA = recorded previous action had A)
  - every changed row with Qmax > 50 (call, ep, x, phase if known, old -> new, old gap)
  - the new argmax on the pit-1 critical rows, and a trap replay: on recorded ground stretches (x 1028-1110) where the
    game was trapped with A held, step the A latch with the new argmax (valid while Mario stays on the ground and the
    action keeps R+B / R+A+B speed); report the first take-off x.
edit = dict(w9=[(action, unit, delta), ...], b9=[(action, delta), ...])
"""
import numpy as np

from p5_groups import D, groups
from pitcommon import HAS_A, NAMES, ROOT, SHORT, weights
from pitcommon2 import H

HC = {0: H(0), 1: H(1)}
W9_REF = weights(1)["9.weight"].astype(np.float64)
B9_REF = weights(1)["9.bias"].astype(np.float64)
PH0 = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]  # call 0 labels for all rows
PHN = {0: "G", 1: "U", 2: "D", 3: "A", 4: "?"}


def phase_of(call, r):
    d = D(call)
    if d["phase"][r] != "-":
        return d["phase"][r]
    if call == 0:
        return PHN[int(PH0[r])]
    return "-"


def apply(edit):
    W9 = W9_REF.copy()
    b9 = B9_REF.copy()
    for a, u, dlt in edit.get("w9", []):
        W9[a, u] += dlt
    for a, dlt in edit.get("b9", []):
        b9[a] += dlt
    return W9, b9


def qs(call, W9, b9):
    Hc = HC[call]
    q_ref = Hc["h"] @ W9_REF.T + B9_REF
    q_new = Hc["h"] @ W9.T + b9
    return q_ref, q_new


def a_cons(prevA, o, n):
    if prevA and HAS_A[o] and not HAS_A[n]:
        return "release added"
    if prevA and not HAS_A[o] and HAS_A[n]:
        return "RELEASE REMOVED"
    if not prevA and not HAS_A[o] and HAS_A[n]:
        return "press added"
    if not prevA and HAS_A[o] and not HAS_A[n]:
        return "PRESS REMOVED"
    return "same A state"


TRAPS = [(1, 7, 1028), (0, 26, 1028), (0, 2, 1028), (1, 18, 1031), (1, 8, 1064), (1, 16, 1058), (1, 6, 1073)]


def evaluate(edit, name, list_high=True):
    W9, b9 = apply(edit)
    print(f"\n################ {name}: " + ", ".join(f"W9[{a},{u}] {d:+.3f}" for a, u, d in edit.get("w9", []))
          + "".join(f", b9[{a}] {d:+.3f}" for a, d in edit.get("b9", [])))
    for call in (0, 1):
        Hc = HC[call]
        d = D(call)
        q_ref, q_new = qs(call, W9, b9)
        a_ref, a_new = q_ref.argmax(1), q_new.argmax(1)
        qmax = q_ref.max(1)
        rows = Hc["rows"]
        reg = np.where(qmax <= 5, "LOW", np.where(qmax <= 50, "MID", "HIGH"))
        ch = a_ref != a_new
        print(f"call {call}: changed {ch.sum()}/{len(rows)}  " + "  ".join(
            f"{g} {int((ch & (reg == g)).sum())}/{int((reg == g).sum())}" for g in ("LOW", "MID", "HIGH")))
        cats = {}
        for j in np.flatnonzero(ch):
            r = rows[j]
            k = f"{reg[j]:4s} {a_cons(bool(d['prevA'][r]), a_ref[j], a_new[j])}"
            cats[k] = cats.get(k, 0) + 1
        for k in sorted(cats):
            print(f"     {cats[k]:5d}  {k}")
        trans = {}
        for j in np.flatnonzero(ch):
            k = f"{reg[j]} {SHORT[NAMES[a_ref[j]]]}->{SHORT[NAMES[a_new[j]]]}"
            trans[k] = trans.get(k, 0) + 1
        top = sorted(trans.items(), key=lambda kv: -kv[1])[:10]
        print("     top transitions: " + ", ".join(f"{k} {v}" for k, v in top))
        if list_high:
            hi = np.flatnonzero(ch & (qmax > 50))
            print(f"     changed rows with Qmax > 50: {len(hi)}")
            for j in hi:
                r = rows[j]
                gap = q_ref[j, a_ref[j]] - q_ref[j, a_new[j]]
                print(f"       c{call} e{d['ep'][r]:2d} x{d['x'][r]:5d} ph {phase_of(call, r)} pA {int(d['prevA'][r])} "
                      f"{SHORT[NAMES[a_ref[j]]]:>4s}->{SHORT[NAMES[a_new[j]]]:<4s} gap {gap:5.2f} Qmax {qmax[j]:6.1f} "
                      f"[{a_cons(bool(d['prevA'][r]), a_ref[j], a_new[j])}]")
    # pit-1 critical rows
    G = groups()
    print("  pit-1 critical rows (new argmax, * = changed):")
    for gname in ("EARLY_PRESS", "TAKEOFF", "HOLD2", "AIRPRESS", "APEX_AIR", "BRAKE_G", "EDGE_PRESS", "TRAP_G"):
        s = []
        for c, r in G[gname]:
            Hc = HC[c]
            j = Hc["pos"][int(r)]
            qn = Hc["h"][j] @ W9.T + b9
            qr = Hc["q"][j]
            an, ar = int(qn.argmax()), int(qr.argmax())
            s.append(f"c{c}e{D(c)['ep'][r]}x{D(c)['x'][r]}:{SHORT[NAMES[an]]}{'*' if an != ar else ''}")
        print(f"    {gname:12s} " + " ".join(s))
    # trap replay
    print("  trap replay (ground, A held at start; latch stepped with the new argmax):")
    for c, e, x0 in TRAPS:
        d = D(c)
        Hc = HC[c]
        rr = [i for i in np.flatnonzero(d["ep"] == e) if d["x"][i] >= x0 and d["phase"][i] == "G" and d["x"][i] <= 1110]
        held = True
        out = []
        res = "no take-off before the edge"
        for i in rr:
            j = Hc["pos"][int(i)]
            an = int((Hc["h"][j] @ W9.T + b9).argmax())
            out.append(f"{d['x'][i]}:{SHORT[NAMES[an]]}")
            if HAS_A[an] and not held:
                res = f"TAKE-OFF at x {d['x'][i]}"
                break
            if an not in (1, 2, 3, 4):
                if not HAS_A[an]:
                    held = False
                out.append("(speed changes: replay stops)")
                res = f"non-right action at x {d['x'][i]}: replay not valid beyond"
                break
            held = HAS_A[an]
        print(f"    c{c} e{e:2d}: " + " ".join(out) + f"  => {res}")
