"""Late-level offline replay of a candidate network against the step-1 network (work/try1.npz).
Exact forward() on every recorded observation (both calls). Reports, for the late level (x >= 940):
  - greedy changes per situation class, A-hold -> release flips and release -> A flips;
  - the pivotal late decisions (mid-block jumps, on-block decisions, 1518, 1792 and pit-2 edges) with
    try1 vs candidate action and a_pref;
  - a global summary (all rows, and G1 x 200-330 / pipe run-ups x 615-915) so collateral elsewhere is visible.
Usage: python work/analysis/late/l30_replay.py CAND.npz [BASELINE.npz]   (paths relative to the packet folder)"""
import sys
import numpy as np
from latelib import load, load_weights, qh, obs_for, valid_rows, short, ROOT, A_ACT, NONA_ACT

cand = load_weights(ROOT / sys.argv[1])
ref = load_weights(ROOT / (sys.argv[2] if len(sys.argv) > 2 else "work/try1.npz"))
HOLDS_A = np.isin(np.arange(12), A_ACT)

PIVOTS = {  # (call, ep, step): label
    (1, 9, 131): "MID k1 died", (1, 10, 225): "MID k1 died", (1, 13, 125): "MID k1 died", (0, 9, 134): "MID k1 died",
    (0, 12, 268): "MID k1 died", (1, 3, 200): "MID k1 passed", (1, 5, 296): "MID k1 passed",
    (1, 24, 300): "MID k1 passed", (1, 6, 184): "MID k1 passed", (1, 26, 192): "MID k1 passed",
    (0, 2, 353): "MID k1 passed",
    (1, 9, 132): "MID k2 died", (1, 10, 226): "MID k2 died", (1, 13, 126): "MID k2 died", (0, 12, 269): "MID k2 died",
    (0, 12, 270): "MID k3 died", (1, 9, 133): "MID k3 died",
    (1, 10, 229): "on blocks, landing (died)", (1, 10, 230): "on blocks, can jump (died)",
    (1, 13, 129): "on blocks, landing (died)", (1, 13, 130): "on blocks, can jump (died)",
    (1, 13, 131): "on blocks, can jump (died)", (1, 9, 136): "on blocks, A held (died)",
    (1, 5, 318): "1518: landing after pit 2", (1, 5, 322): "1518: air, L", (1, 5, 323): "1518: air, LA",
    (1, 5, 325): "1518: air, LA", (1, 5, 326): "1518: air, LA", (1, 5, 327): "1518: last",
    (0, 2, 384): "post-pit-2 Goombas, ground (random jump saved)", (0, 2, 385): "post-pit-2 Goombas (random RAB)",
    (0, 2, 410): "1792: A press while falling", (0, 2, 412): "1792: A-held landing", (0, 2, 413): "1792 ground",
    (0, 2, 414): "1792 ground", (0, 2, 415): "1792 ground",
    (1, 3, 218): "pit-2 edge", (1, 3, 219): "pit-2 edge", (1, 6, 203): "pit-2 edge", (1, 6, 204): "pit-2 edge",
    (1, 24, 318): "pit-2 edge", (1, 24, 319): "pit-2 edge", (1, 26, 211): "pit-2 edge", (1, 26, 212): "pit-2 edge",
}


def classes(tr, z, rows):
    x = tr["x_before"][rows]
    ft = z["mario_row_bottom"][rows]
    gnd = z["on_ground"][rows].astype(bool)
    out = np.full(len(rows), "", dtype=object)
    out[(x >= 940) & (x < 1100)] = "pit1 run-up/take-off (940-1100)"
    out[(x >= 1100) & (x < 1150)] = "pit1 flight/landing (1100-1150)"
    out[(x >= 1150) & (x < 1200)] = "after pit1 (1150-1200)"
    out[(x >= 1200) & (x < 1290) & (ft >= 0) & (ft <= 56)] = "mid-block height (1200-1290, ft<=56)"
    out[(x >= 1200) & (x < 1290) & ((ft > 56) | (ft < 0))] = "low / under blocks (1200-1290)"
    out[(x >= 1290) & (x < 1380)] = "pit2 run-up (1290-1380)"
    out[x >= 1380] = "pit2 and beyond (>=1380)"
    return out, gnd


tot = {}
for call in (0, 1):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    obs = obs_for(tr, rows)
    qr, _ = qh(ref, obs)
    qc, _ = qh(cand, obs)
    gr, gc = qr.argmax(1), qc.argmax(1)
    apr = qr[:, A_ACT].max(1) - qr[:, NONA_ACT].max(1)
    apc = qc[:, A_ACT].max(1) - qc[:, NONA_ACT].max(1)
    ch = gr != gc
    flipA2N = HOLDS_A[gr] & ~HOLDS_A[gc]
    flipN2A = ~HOLDS_A[gr] & HOLDS_A[gc]
    x = tr["x_before"][rows]
    cl, gnd = classes(tr, z, rows)
    print(f"=== call {call}: {len(rows)} rows, greedy changes {ch.sum()} ({100*ch.mean():.2f}%), A->noA {flipA2N.sum()}, noA->A {flipN2A.sum()}")
    for name, m in (("G1 x 200-330", (x >= 200) & (x < 330)), ("pipe run-ups x 615-915", (x >= 615) & (x < 915)),
                    ("stuck (try1 qmax < 5)", qr.max(1) < 5)):
        print(f"   {name}: n {m.sum()}, changes {(ch & m).sum()}, A->noA {(flipA2N & m).sum()}, noA->A {(flipN2A & m).sum()}")
    for c in sorted(set(cl) - {""}):
        m = cl == c
        print(f"   {c}: n {m.sum()}, changes {(ch & m).sum()} (A->noA {(flipA2N & m).sum()}, noA->A {(flipN2A & m).sum()})")
    # early ascent (k = 1..3 after every recorded take-off), by take-off region: cut jumps (A->noA) and new holds
    REG = [("start", 0, 200), ("G1", 200, 330), ("bricks", 330, 420), ("pipe1", 420, 480), ("pipe2", 480, 615),
           ("pipe3", 615, 740), ("pipe4", 740, 915), ("pit1", 915, 1110), ("MID", 1140, 1200), ("post", 1200, 1330),
           ("pit2", 1330, 1430), ("far", 1430, 4000)]
    pos_all = {r: j for j, r in enumerate(rows)}
    asc = {n: [0, 0, 0] for n, _, _ in REG}
    ep_, st_, xb_ = tr["episode"], tr["step"], tr["x_before"]
    for i0 in np.flatnonzero(z["jump_start"]):
        reg = next((n for n, a, b in REG if a <= xb_[i0] < b), None)
        if reg is None:
            continue
        for k in (1, 2, 3):
            i = i0 + k
            if i < len(ep_) and ep_[i] == ep_[i0] and st_[i] == st_[i0] + k and i in pos_all:
                j = pos_all[i]
                asc[reg][0] += 1
                asc[reg][1] += int(flipA2N[j])
                asc[reg][2] += int(flipN2A[j])
    print("   early ascent k1-3 by take-off region: n / A->noA (cut) / noA->A: " +
          ", ".join(f"{n} {v[0]}/{v[1]}/{v[2]}" for n, v in asc.items() if v[0]))
    late = np.flatnonzero(ch & (x >= 940))
    for j in late:
        i = rows[j]
        print(f"      change ep {tr['episode'][i]:2d} s {tr['step'][i]:4d} x {x[j]:4d} ft {z['mario_row_bottom'][i]:3d} "
              f"{'G' if gnd[j] else 'air'}: {short(gr[j])} -> {short(gc[j])} (aP {apr[j]:+.2f} -> {apc[j]:+.2f})")
    pos = {r: j for j, r in enumerate(rows)}
    print("   pivotal late decisions (recorded action; try1 greedy (aP) -> candidate greedy (aP)):")
    for (cc, e, s), lab in PIVOTS.items():
        if cc != call:
            continue
        m = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))
        if not len(m) or int(m[0]) not in pos:
            continue
        j = pos[int(m[0])]
        i = rows[j]
        flag = "  CHANGED" if gr[j] != gc[j] else ""
        print(f"      e{e:2d} s{s:4d} x{x[j]:5d} {lab:40s} rec {short(tr['action'][i]):3s}{'*' if tr['random'][i] else ' '} | "
              f"{short(gr[j]):3s} ({apr[j]:+6.2f}) -> {short(gc[j]):3s} ({apc[j]:+6.2f}){flag}")
