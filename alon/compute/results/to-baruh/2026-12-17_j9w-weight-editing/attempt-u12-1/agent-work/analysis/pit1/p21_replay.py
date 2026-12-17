"""Offline replay of a candidate against step 3 (work/try3.npz) on every recorded observation of calls 0-4.

Exact forward() (util.qh -> mario_tool.forward) for the candidate on all valid rows; step-3 Q from cache3 (exact, see
p02_cache.py). Nothing is played. A 'change' = the greedy action differs on a non-random row (random rows are counted
apart: the game takes the random action there anyway).
Reports:
  1. per call: changes, A-hold -> release, release -> A-hold, Left -> non-Left, non-Left -> Left; by x zone and
     ground (feet 70-74) / air; and by pit-1 zone (zones.npz);
  2. pit-1 take-offs: every long-jump take-off (LJTO) and ascent row (LJASC) that changes from A to non-A (= cut);
  3. step-1/2/3 pivots: rows where removing a step's edits changes the step-3 greedy action; kept by the candidate?;
  4. the first changed non-random decision of every game of call 4 (and of calls 0-3), and whether it lies before
     the game's recorded end;
  5. the full list of changed decisions (call, ep, step, x, feet, zone, step-3 -> candidate, Left lead).
Usage: python p21_replay.py CAND.npz [--quiet]   (path relative to the packet folder)  -> replay_<name>.txt
"""
import sys
from pathlib import Path

import numpy as np

from p1lib import HERE, ROOT, CALLS, cache, load, load_weights, qh, obs_for, SHORT, HOLDS_A, HOLDS_L, TRY3

cand_path = sys.argv[1]
quiet = "--quiet" in sys.argv
name = Path(cand_path).stem
wc = load_weights(ROOT / cand_path)
w3 = load_weights(TRY3)
w2 = load_weights(ROOT / "work" / "try2.npz")
ZONES = [("START", 0, 200), ("G1", 200, 330), ("BRICKS", 330, 430), ("PIPES", 430, 740), ("G34", 740, 898),
         ("P4", 898, 944), ("PIT1", 944, 1140), ("MID", 1140, 1290), ("PIT2", 1290, 1424), ("PAIR", 1424, 1545),
         ("LATE", 1545, 99999)]
PZ = ["-", "DESC", "LAND", "HOP", "RUN", "LJTO", "LJASC", "HOPAIR", "F2GND", "P1AIR"]
zz = np.load(HERE / "zones.npz")


def zone_of(x):
    for n, lo, hi in ZONES:
        if lo <= x < hi:
            return n
    return "?"


def step_contribs(h):
    """Q contributions of each step's edits in try3 (n, 12) per step."""
    n = len(h)
    s1 = np.zeros((n, 12))
    s1[:, 2] += 0.20 * h[:, 367]
    s1 += np.outer(h[:, 0], w3["9.weight"][:, 0])
    s2 = np.zeros((n, 12))
    for u in (7, 1, 2):
        s2 += np.outer(h[:, u], w3["9.weight"][:, u])
    s2 += np.outer(h[:, 10], w2["9.weight"][:, 10])  # step 2's unit 10 column (R+B 2.0)
    s3 = np.zeros((n, 12))
    s3[:, 5] += 0.6 * h[:, 122]
    s3 += np.outer(h[:, 10], w3["9.weight"][:, 10] - w2["9.weight"][:, 10])  # R+B 2.0 -> 10.0
    s3 += np.outer(h[:, 4], w3["9.weight"][:, 4])
    return {"step1": s1, "step2": s2, "step3": s3}


out = []
tot = {}
pivots = {"step1": [0, 0], "step2": [0, 0], "step3": [0, 0]}
changes_all = []
first_change = {}
for call in CALLS:
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    qc, hc = qh(wc, obs_for(tr, rows))
    q3 = c["q"].astype(np.float64)
    h3 = np.maximum(c["pre"], 0).astype(np.float64)
    # fast-path check: candidate Q = step-3 Q + new unit contributions (units whose 7.weight row differs)
    diff_units = np.unique(np.nonzero(wc["7.weight"] != w3["7.weight"])[0])
    diff_cols = np.unique(np.nonzero(wc["9.weight"] != w3["9.weight"])[1])
    fast = q3 + (wc["9.bias"] - w3["9.bias"])
    for u in np.union1d(diff_units, diff_cols):
        fast = fast + np.outer(hc[:, u], wc["9.weight"][:, u]) - np.outer(h3[:, u], w3["9.weight"][:, u])
    err = np.abs(fast - qc).max()
    g3, gc = q3.argmax(1), qc.argmax(1)
    rnd = tr["random"][rows].astype(bool)
    xb = tr["x_before"][rows]
    rb = z["mario_row_bottom"][rows]
    gnd = (rb >= 70) & (rb <= 74)
    pz = zz[f"zone_{call}"][rows]
    ch = (g3 != gc) & ~rnd
    chr_ = (g3 != gc) & rnd
    a2n = ch & HOLDS_A[g3] & ~HOLDS_A[gc]
    n2a = ch & ~HOLDS_A[g3] & HOLDS_A[gc]
    l2n = ch & HOLDS_L[g3] & ~HOLDS_L[gc]
    n2l = ch & ~HOLDS_L[g3] & HOLDS_L[gc]
    out.append(f"\n===== call {call}: {len(rows)} valid rows; fast-path check max |dQ| {err:.2e}; units with active new "
               f"rows: {[int(u) for u in diff_units]}; max new-unit activation {hc[:, diff_units].max() if len(diff_units) else 0:.2f}")
    out.append(f"changes (non-random) {ch.sum()} | random rows whose greedy changed {chr_.sum()} | A->release {a2n.sum()} "
               f"| release->A {n2a.sum()} | Left->non-Left {l2n.sum()} | non-Left->Left {n2l.sum()}")
    zl = []
    for n, lo, hi in ZONES:
        m = ch & (xb >= lo) & (xb < hi)
        if m.any():
            zl.append(f"{n} {m.sum()} (ground {(m & gnd).sum()}, air {(m & ~gnd).sum()})")
    out.append("by x zone: " + ("; ".join(zl) if zl else "none"))
    pl = [f"{PZ[k]} {(ch & (pz == k)).sum()}/{(pz == k).sum()}" for k in range(1, 10) if (ch & (pz == k)).any()]
    out.append("by pit-1 zone (changed/rows): " + (", ".join(pl) if pl else "none"))
    cut = ch & np.isin(pz, [5, 6]) & HOLDS_A[g3] & ~HOLDS_A[gc]
    out.append(f"pit-1 long-jump take-off/ascent rows cut (A -> non-A): {cut.sum()} of {np.isin(pz, [5, 6]).sum()}")
    # pivots
    for k, s in step_contribs(h3).items():
        gm = (q3 - s).argmax(1)
        piv = (gm != g3) & ~rnd
        kept = piv & (gc == g3)
        pivots[k][0] += piv.sum()
        pivots[k][1] += kept.sum()
        lost = np.flatnonzero(piv & (gc != g3))
        out.append(f"{k} pivots: {piv.sum()} rows, kept {kept.sum()}" +
                   ("" if not len(lost) else " | NOT kept: " + ", ".join(
                       f"e{tr['episode'][rows[j]]} s{tr['step'][rows[j]]} x{xb[j]} {SHORT[g3[j]]}->{SHORT[gc[j]]}" for j in lost)))
    # first change per game
    for e in np.unique(tr["episode"]):
        m = np.flatnonzero((tr["episode"][rows] == e) & ch)
        maxx = res["episodes"][e]["max_x"]
        if len(m):
            j = m[0]
            first_change[(call, int(e))] = (int(tr["step"][rows[j]]), int(xb[j]), zone_of(xb[j]), PZ[pz[j]],
                                            SHORT[g3[j]], SHORT[gc[j]], int(rb[j]), maxx, res["episodes"][e]["end"])
        else:
            first_change[(call, int(e))] = None
    for j in np.flatnonzero(ch | chr_):
        i = rows[j]
        lead = q3[j][HOLDS_L].max() - q3[j][~HOLDS_L].max()
        changes_all.append((call, int(tr["episode"][i]), int(tr["step"][i]), int(xb[j]), int(rb[j]), zone_of(xb[j]),
                            PZ[pz[j]], SHORT[g3[j]], SHORT[gc[j]], float(lead), bool(rnd[j]),
                            float(hc[j, diff_units].max()) if len(diff_units) else 0.0))
    tot[call] = (ch.sum(), a2n.sum(), n2a.sum(), l2n.sum(), n2l.sum())
    np.save(HERE / f"cq_{name}_{call:03d}.npy", qc.astype(np.float32))

out.append("\n===== totals per call (changes, A->release, release->A, Left->non-Left, non-Left->Left): " +
           "; ".join(f"c{c}: {v}" for c, v in tot.items()))
out.append("step pivots kept: " + ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in pivots.items()))
out.append("\n===== first changed non-random decision per game (step, x, zone, pit-1 zone, step-3 -> cand, feet) "
           "| recorded max x, end")
for call in CALLS:
    lines = []
    for (cc, e), v in sorted(first_change.items()):
        if cc != call:
            continue
        if v is None:
            lines.append(f"  c{call} e{e:2d}: unchanged")
        else:
            lines.append(f"  c{call} e{e:2d}: s{v[0]} x {v[1]} {v[2]} {v[3]} {v[4]} -> {v[5]} (feet {v[6]}) | max {v[7]} {v[8]}")
    nch = sum(1 for (cc, e), v in first_change.items() if cc == call and v is not None)
    out.append(f" call {call}: {nch} games with a change")
    if call == 4 or not quiet:
        out.extend(lines)
out.append("\n===== all changed decisions (call ep step x feet zone pit1zone step3->cand leftlead random h_new)")
for r in changes_all:
    out.append(f"  c{r[0]} e{r[1]:2d} s{r[2]:3d} x {r[3]:4d} feet {r[4]:3d} {r[5]:6s} {r[6]:6s} {r[7]:4s}->{r[8]:4s} "
               f"lead {r[9]:+6.2f}{' RANDOM' if r[10] else ''} h {r[11]:.2f}")
txt = "\n".join(out) + "\n"
(HERE / f"replay_{name}.txt").write_text(txt, encoding="utf-8")
print(txt if not quiet else "\n".join(out[:80]))
