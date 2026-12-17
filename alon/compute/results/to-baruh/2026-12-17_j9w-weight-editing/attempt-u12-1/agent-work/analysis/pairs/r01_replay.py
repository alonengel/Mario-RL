"""Offline replay of a candidate network against the step-2 network (work/try2.npz) on every recorded observation of
calls 0-3 (exact forward() via util.qh). Random rows are excluded from the change counts (the game takes the random
action there whatever the network says).
Reports:
  1. per call: greedy changes, A-hold -> release, release -> A, Left -> non-Left, non-Left -> Left, by zone and ground/air;
  2. the post-pit-2 pair arrivals (and the gap-3-4 pair games): every decision at x 1440-1530 with step-2 vs candidate
     greedy, a_pref, Q[RAB]-Q[greedy] and the detected first-Goomba distance;
  3. the step-2 pivots (rows where step-2's own copies 1, 2, 7, 10 or step-1's unit 0 are active and decide): kept?;
  4. per game and call: the first changed non-random decision (step, x, zone, ref -> cand, A kind), and whether it lies
     before the game's max x (only then can the recorded outcome change).
Usage: python work/analysis/pairs/r01_replay.py CAND.npz [REF.npz] [--brief]"""
import sys
import numpy as np
from pairlib import load, load_weights, qh, obs_for, short, a_pref, ROOT, A_ACT, L_ACT, HERE
from pairrows import ARR

args = [a for a in sys.argv[1:] if not a.startswith("--")]
brief = "--brief" in sys.argv
cand = load_weights(ROOT / args[0])
refp = args[1] if len(args) > 1 else "work/try2.npz"
ref = load_weights(ROOT / refp)
HA = np.isin(np.arange(12), A_ACT)
HL = np.isin(np.arange(12), L_ACT)
ZONES = [("START", 0, 200), ("G1", 200, 330), ("BRICKS", 330, 430), ("PIPES", 430, 740), ("G34", 740, 900),
         ("PIT1", 900, 1140), ("MID", 1140, 1290), ("PIT2", 1290, 1424), ("PAIR", 1424, 1545), ("LATE", 1545, 9999)]
dc = dict(np.load(HERE / "dc_all.npz", allow_pickle=True)) if (HERE / "dc_all.npz").exists() else None
G34 = {1: [15, 28], 2: [15, 28]}


def zone_of(x):
    for n, a, b in ZONES:
        if a <= x < b:
            return n
    return "?"


offset = 0
tot = {"ch": 0, "a2n": 0, "n2a": 0, "l2n": 0, "n2l": 0}
for call in range(4):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    obs = obs_for(tr, rows)
    qc, hc = qh(cand, obs)
    qr = c["q"] if refp == "work/try2.npz" else qh(ref, obs)[0]
    gr, gc = qr.argmax(1), qc.argmax(1)
    rnd = tr["random"][rows]
    x = tr["x_before"][rows]
    ep, st = tr["episode"][rows], tr["step"][rows]
    gnd = z["on_ground"][rows].astype(bool) | ((z["mario_row_bottom"][rows] >= 70) & (z["mario_row_bottom"][rows] <= 74)
                                                & ~z["ascending"][rows].astype(bool))
    ch = (gr != gc) & ~rnd
    a2n = ch & HA[gr] & ~HA[gc]
    n2a = ch & ~HA[gr] & HA[gc]
    l2n = ch & HL[gr] & ~HL[gc]
    n2l = ch & ~HL[gr] & HL[gc]
    for k, v in (("ch", ch), ("a2n", a2n), ("n2a", n2a), ("l2n", l2n), ("n2l", n2l)):
        tot[k] += int(v.sum())
    dcl = dc["dc1"][offset:offset + len(rows)] if dc is not None else np.full(len(rows), np.nan)
    offset += len(rows)
    print(f"=== call {call}: {len(rows)} rows ({(~rnd).sum()} non-random); changed {ch.sum()} "
          f"(A->noA {a2n.sum()}, noA->A {n2a.sum()}, L->noL {l2n.sum()}, noL->L {n2l.sum()})")
    for n, a, b in ZONES:
        m = (x >= a) & (x < b)
        if (ch & m).sum() == 0:
            continue
        print(f"   {n:6s} n {m.sum():5d}: changed {(ch & m).sum():3d} (ground {(ch & m & gnd).sum()}, air {(ch & m & ~gnd).sum()}); "
              f"A->noA {(a2n & m).sum()}, noA->A {(n2a & m).sum()} (ground {(n2a & m & gnd).sum()}), "
              f"L->noL {(l2n & m).sum()}, noL->L {(n2l & m).sum()}")
    if not brief:
        lst = np.flatnonzero(ch & ((x < 1424) | (x >= 1545)))
        if len(lst):
            print(f"   changes outside the pair zone ({len(lst)}):")
            for p in lst[:300]:
                print(f"     ep {ep[p]:2d} s{st[p]:4d} x {x[p]:5d} {zone_of(x[p]):6s} {'gnd' if gnd[p] else 'air'} "
                      f"ft {z['mario_row_bottom'][rows[p]]:3d} Ah{int(z['a_held_prev'][rows[p]]):+d} "
                      f"{short(gr[p])}->{short(gc[p])} aP {a_pref(qr[p]):+.2f}->{a_pref(qc[p]):+.2f} "
                      f"dead-unit h: " + " ".join(f"{u}:{hc[p, u]:.2f}" for u in (6, 8, 9) if hc[p, u] > 0))
    # 2. pair arrivals
    print(f"   -- post-pit-2 arrivals (x 1440-1530): step-2 -> candidate")
    for e in ARR.get(call, []):
        m = np.flatnonzero((ep == e) & (x >= 1440) & (x <= 1530))
        line = []
        for p in m:
            mark = "*" if rnd[p] else ""
            chg = "!" if gr[p] != gc[p] else ""
            line.append(f"s{st[p]} x{x[p]} {'G' if gnd[p] else 'a'} d{dcl[p]:.0f} {short(gr[p])}{chg}{short(gc[p]) if chg else ''}{mark}"
                        f"(aP{a_pref(qc[p]):+.1f} RAB{qc[p, 4] - qc[p].max():+.1f})")
        print(f"     ep {e:2d} (max {res['episodes'][e]['max_x']}): " + "; ".join(line))
    for e in G34.get(call, []):
        m = np.flatnonzero((ep == e) & (x >= 790) & (x <= 840))
        line = [f"s{st[p]} x{x[p]} {'G' if gnd[p] else 'a'} d{dcl[p]:.0f} {short(gr[p])}{'!' + short(gc[p]) if gr[p] != gc[p] else ''}"
                f"{'*' if rnd[p] else ''}" for p in m]
        print(f"     G34 ep {e:2d} (max {res['episodes'][e]['max_x']}): " + "; ".join(line))
    # 3. step-2 pivots: rows where an earlier copy unit is active and the step-2 greedy differs from what it would be
    #    without that unit (i.e. the copy decides). Are they kept by the candidate?
    W9r, hr = ref["9.weight"], None
    _, hr = qh(ref, obs) if refp != "work/try2.npz" else (None, c["h"])
    lost = []
    npiv = 0
    for u in (0, 1, 2, 7, 10):
        act = hr[:, u] > 0
        if not act.any():
            continue
        q_wo = qr - hr[:, u:u + 1] * W9r[:, u][None, :]
        decided = act & (q_wo.argmax(1) != gr) & ~rnd
        npiv += int(decided.sum())
        for p in np.flatnonzero(decided & (gc != gr)):
            lost.append(f"unit {u} ep {ep[p]} s{st[p]} x {x[p]}: {short(gr[p])}->{short(gc[p])}")
    print(f"   -- step-1/2 copy pivots (copy decides the step-2 greedy): {npiv}, changed by the candidate: {len(lost)}"
          + ("" if not lost else "\n     " + "\n     ".join(lost)))
    # 4. first change per game
    print("   -- first changed non-random decision per game:")
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero((ep == e) & ch)
        if not len(m):
            continue
        p = m[0]
        kind = "A->noA" if a2n[p] else ("noA->A" if n2a[p] else ("L->noL" if l2n[p] else ("noL->L" if n2l[p] else "other")))
        before = "BEFORE max x" if x[p] < r["max_x"] else "after max x"
        print(f"     ep {e:2d} max {r['max_x']:4d}: s{st[p]} x {x[p]} {zone_of(x[p])} {'gnd' if gnd[p] else 'air'} "
              f"{short(gr[p])}->{short(gc[p])} ({kind}), d{dcl[p]:.0f}; {before}; changes in game {len(m)}")
print(f"TOTAL non-random changes {tot['ch']} (A->noA {tot['a2n']}, noA->A {tot['n2a']}, L->noL {tot['l2n']}, noL->L {tot['n2l']})")
