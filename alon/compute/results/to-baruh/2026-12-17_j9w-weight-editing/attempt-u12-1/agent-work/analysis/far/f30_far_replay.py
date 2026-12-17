"""Offline replay of a candidate network against a reference (default: step 3 = work/try3.npz) on every recorded
observation of calls 0-4 whose 4 pictures are recorded. Nothing is played.
Q is computed exactly: the conv features are computed once per call (protected layers, identical in every network),
then relu(F @ W7.T + b7) @ W9.T + b9 for each network (checked against util.qh / the call-4 recording at start).
A 'changed decision' = the greedy action differs on a non-random row (random rows are counted apart).
Reports:
  1. per call: changes, A-hold -> release, release -> A, Left -> non-Left, non-Left -> Left; by zone and ground/air
  2. copy-unit pivots of the reference (rows where unit 0, 1, 2, 4, 7 or 10 is active and decides the reference greedy,
     and rows where step 3's unit-122 A vote (+0.6 per unit) decides it): kept by the candidate?
  3. far pivots (F2 deaths: last falling decision, A-held landing, next decision; the early hops; the Koopa take-offs
     and holds of the passing games; the ? block jumps; the Goomba pair at x 1800; the post-pit-2 take-offs of call 4)
  4. first changed non-random decision of every game of call 4 (and of calls 0-3, brief)
Usage: python work/analysis/far/f30_far_replay.py CAND.npz [REF.npz] [--list]
"""
import sys
import numpy as np
from farlib import load, load_weights, features, obs_for, qh, short, tag, ROOT, A_ACT, L_ACT, valid_rows

args = [a for a in sys.argv[1:] if not a.startswith("--")]
LIST = "--list" in sys.argv
cand = load_weights(ROOT / args[0])
refp = args[1] if len(args) > 1 else "work/try3.npz"
ref = load_weights(ROOT / refp)
HA = np.isin(np.arange(12), A_ACT)
HL = np.isin(np.arange(12), L_ACT)
ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 714),
         ("P3", 714, 770), ("GAP34", 770, 880), ("P4", 880, 944), ("PIT1RUN", 944, 1104), ("PIT1", 1104, 1136),
         ("MID", 1136, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1424), ("PAIR", 1424, 1560),
         ("KOOPA", 1560, 1700), ("QBLK", 1700, 1800), ("FAR", 1800, 99999)]
PIV = [
    (0, 2, 410, "F2 c0e2 fall-1"), (0, 2, 411, "F2 c0e2 FALL"), (0, 2, 412, "F2 c0e2 LAND"), (0, 2, 413, "F2 c0e2 land+1"),
    (2, 21, 217, "F2 c2e21 FALL"), (2, 21, 218, "F2 c2e21 LAND"), (2, 21, 219, "F2 c2e21 land+1"),
    (2, 24, 363, "F2 c2e24 FALL"), (2, 24, 364, "F2 c2e24 LAND"), (2, 24, 365, "F2 c2e24 land+1"),
    (4, 4, 197, "F2 c4e4 FALL"), (4, 4, 198, "F2 c4e4 LAND"), (4, 4, 199, "F2 c4e4 land+1"),
    (4, 24, 341, "F2 c4e24 FALL"), (4, 24, 342, "F2 c4e24 LAND"), (4, 24, 343, "F2 c4e24 land+1"),
    (2, 21, 212, "early hop k0"), (2, 21, 213, "early hop k1"), (2, 21, 215, "re-press"),
    (4, 24, 337, "early hop k0"), (4, 24, 338, "early hop k1"), (4, 24, 339, "re-press"),
    (0, 2, 397, "Koopa jump k0"), (0, 2, 398, "Koopa jump k1"), (0, 2, 399, "Koopa jump k2"),
    (2, 24, 338, "Koopa jump k0"), (2, 24, 339, "Koopa jump k1"), (2, 24, 340, "Koopa jump k2"),
    (4, 3, 239, "Koopa jump k0"), (4, 3, 240, "Koopa jump k1"), (4, 3, 241, "Koopa jump k2"),
    (4, 10, 215, "Koopa jump k0"), (4, 10, 216, "Koopa jump k1"),
    (4, 18, 208, "Koopa jump k0"), (4, 18, 209, "Koopa jump k1"), (4, 18, 210, "Koopa jump k2"),
    (4, 3, 245, "?-block top jump"), (4, 18, 216, "?-block top jump"), (4, 18, 224, "?-block top jump"),
    (2, 24, 352, "pair1800 jump k0"), (2, 24, 353, "pair1800 k1"), (2, 24, 355, "pair1800 fall"),
    (2, 24, 356, "pair1800 stomp"),
    (4, 10, 239, "pair1800 fall"), (4, 10, 240, "pair1800 stomp"), (4, 10, 241, "pair1800 bounce"),
    (4, 3, 252, "pair1800 fall"), (4, 18, 227, "pair1800 fall"),
    (4, 3, 228, "pit2-pair A take-off"), (4, 4, 188, "pit2-pair A take-off"), (4, 10, 204, "pit2-pair A take-off"),
    (4, 18, 198, "pit2-pair A take-off"), (4, 24, 330, "pit2-pair A (falling)"), (4, 24, 331, "pit2-pair A (landing)"),
]


def zone_of(x):
    for n, a, b in ZONES:
        if a <= x < b:
            return n
    return "?"


def lin(w, F):
    h = np.maximum(F @ w["7.weight"].T.astype(np.float64) + w["7.bias"].astype(np.float64), 0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64), h


print(f"candidate {args[0]} vs reference {refp}")
diff_keys = [k for k in cand if cand[k].shape != ref[k].shape or (cand[k] != ref[k]).any()]
print("arrays that differ:", diff_keys, {k: int((cand[k] != ref[k]).sum()) for k in diff_keys})
tot = dict(ch=0, a2n=0, n2a=0, l2n=0, n2l=0)
piv_out = []
first4 = []
for call in range(5):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    F = np.concatenate([features(ref, obs_for(tr, rows[s:s + 2048])).astype(np.float64)
                        for s in range(0, len(rows), 2048)])
    qr, hr = lin(ref, F)
    qc, hc = lin(cand, F)
    if call == 0:
        samp = rows[::97]
        qx, _ = qh(cand, obs_for(tr, samp))
        print(f"exactness check (candidate, call 0, {len(samp)} rows): max |Q - qh| "
              f"{np.abs(qx - qc[::97]).max():.2e}")
    if call == 4 and refp.endswith("try3.npz"):
        print(f"exactness check (reference vs call-4 recording): max |dQ| {np.abs(qr - tr['q'][rows]).max():.2e}, "
              f"argmax agree {(qr.argmax(1) == tr['q'][rows].argmax(1)).mean():.4f}")
    gr, gc = qr.argmax(1), qc.argmax(1)
    rnd = tr["random"][rows]
    x = tr["x_before"][rows]
    ep, st = tr["episode"][rows], tr["step"][rows]
    ft = z["mario_row_bottom"][rows]
    gnd = z["on_ground"][rows].astype(bool) | ((ft >= 70) & (ft <= 74) & ~z["ascending"][rows].astype(bool))
    ch = (gr != gc) & ~rnd
    a2n, n2a = ch & HA[gr] & ~HA[gc], ch & ~HA[gr] & HA[gc]
    l2n, n2l = ch & HL[gr] & ~HL[gc], ch & ~HL[gr] & HL[gc]
    for k, v in (("ch", ch), ("a2n", a2n), ("n2a", n2a), ("l2n", l2n), ("n2l", n2l)):
        tot[k] += int(v.sum())
    print(f"\n=== call {call}: {len(rows)} rows ({(~rnd).sum()} non-random); changed {ch.sum()} "
          f"(+{((gr != gc) & rnd).sum()} random rows); A->noA {a2n.sum()}, noA->A {n2a.sum()}, "
          f"L->noL {l2n.sum()}, noL->L {n2l.sum()}")
    for n, a, b in ZONES:
        m = (x >= a) & (x < b)
        if (ch & m).sum() == 0:
            continue
        print(f"   {n:7s} rows {m.sum():5d}: changed {(ch & m).sum():3d} (ground {(ch & m & gnd).sum()}, air "
              f"{(ch & m & ~gnd).sum()}); A->noA {(a2n & m).sum()}, noA->A {(n2a & m).sum()}, L->noL {(l2n & m).sum()}, "
              f"noL->L {(n2l & m).sum()}")
    if LIST:
        for p in np.flatnonzero(ch):
            i = rows[p]
            print(f"     e{ep[p]:2d} s{st[p]:4d} x{x[p]:5d} {zone_of(x[p]):7s} ft{ft[p]:3d} {tag(z, i)} "
                  f"Ah{z['a_held_prev'][i]:+d} {short(gr[p])}->{short(gc[p])}")
    # 2. copy pivots of the reference
    W9r = ref["9.weight"].astype(np.float64)
    lost, npiv = [], 0
    for u in (0, 1, 2, 4, 7, 10):
        act = hr[:, u] > 0
        if not act.any():
            continue
        q_wo = qr - hr[:, u:u + 1] * W9r[:, u][None, :]
        dec = act & (q_wo.argmax(1) != gr) & ~rnd
        npiv += int(dec.sum())
        for p in np.flatnonzero(dec & (gc != gr)):
            lost.append(f"unit {u} e{ep[p]} s{st[p]} x{x[p]}: {short(gr[p])}->{short(gc[p])}")
    v122 = W9r[5, 122] - (-0.6724)  # step-3 increment of the A weight of unit 122 (0 if ref is not step 3)
    dec122 = np.zeros(len(rows), bool)
    if abs(v122) > 1e-6:
        q_wo = qr.copy()
        q_wo[:, 5] -= v122 * hr[:, 122]
        dec122 = (hr[:, 122] > 0) & (q_wo.argmax(1) != gr) & ~rnd
        for p in np.flatnonzero(dec122 & (gc != gr)):
            lost.append(f"122-vote e{ep[p]} s{st[p]} x{x[p]}: {short(gr[p])}->{short(gc[p])}")
    print(f"   copy-unit pivots of the reference: {npiv} (+{dec122.sum()} unit-122 vote pivots); changed by the "
          f"candidate: {len(lost)}" + ("" if not lost else "\n     " + "\n     ".join(lost[:40])))
    # 3. far pivots
    for (cc, e, s, lab) in PIV:
        if cc != call:
            continue
        p = np.flatnonzero((ep == e) & (st == s))
        if not len(p):
            continue
        p = p[0]
        i = rows[p]
        apr = qr[p, A_ACT].max() - np.delete(qr[p], A_ACT).max()
        apc = qc[p, A_ACT].max() - np.delete(qc[p], A_ACT).max()
        piv_out.append(f"   c{call} e{e:2d} s{s:4d} x{x[p]:5d} ft{ft[p]:3d} {tag(z, i)} Ah{z['a_held_prev'][i]:+d} "
                       f"rec {short(tr['action'][i])}{'*' if rnd[p] else ' '} ref {short(gr[p]):>3s} -> cand "
                       f"{short(gc[p]):>3s} {'CHANGED' if gr[p] != gc[p] else '       '} aP {apr:+6.2f} -> {apc:+6.2f}  {lab}")
    # 4. first change per game
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero((ep == e) & ch)
        if call == 4:
            if not len(m):
                first4.append(f"   e{e:2d} (max {r['max_x']:4d}): no change")
                continue
            p = m[0]
            i = rows[p]
            kind = ("A->noA" if a2n[p] else "noA->A" if n2a[p] else "L->noL" if l2n[p] else "noL->L" if n2l[p]
                    else "other")
            first4.append(f"   e{e:2d} (max {r['max_x']:4d}): s{st[p]} x{x[p]} {zone_of(x[p])} ft{ft[p]} {tag(z, i)} "
                          f"Ah{z['a_held_prev'][i]:+d} {short(gr[p])}->{short(gc[p])} ({kind}); "
                          f"{'BEFORE' if x[p] < r['max_x'] else 'after'} max x; {len(m)} changes in the game")
        elif len(m):
            p = m[0]
            print(f"   first change e{e:2d} (max {r['max_x']}): s{st[p]} x{x[p]} {zone_of(x[p])} "
                  f"{short(gr[p])}->{short(gc[p])}; {len(m)} changes")
print(f"\nTOTAL non-random changes {tot['ch']} (A->noA {tot['a2n']}, noA->A {tot['n2a']}, L->noL {tot['l2n']}, "
      f"noL->L {tot['n2l']})")
print("\n=== far pivots (reference -> candidate) ===")
print("\n".join(piv_out))
print("\n=== call 4: first changed non-random decision per game ===")
print("\n".join(first4))
