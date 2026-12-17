"""Counterfactual chain of a candidate along each recorded game (offline; no playing).

Reference = the recorded play. Call 2 was played by step 2 itself, so there the chain is exact. Calls 0, 1, 3 were
played by other networks (base, try1, try3a): the chain is valid only up to the first non-random decision where the
step-2 greedy action differs from the recorded action ('PREFIX END').
Walk the decisions with the candidate's greedy action (random rows keep the recorded action) and track the A state of
both. A decision is physically identical when direction and B are the same and the A difference cannot matter:
  * on the ground: neither starts a jump (a jump starts when A is pressed with A released in the previous decision);
    ground = on_ground or feet row 70-75 while not rising;
  * falling (descending): A has no effect on a fall (g1 area, g18_fall_physics.py).
The first physical difference ends the chain: NEW JUMP, JUMP REMOVED, HOLD CUT/ADDED, or MOVE (direction or B).
For each game: the end of the chain (step, x, zone, type, ref -> cand, Goomba distance) relative to the game's max x.
Usage: python work/analysis/pairs/r02_chain.py CAND.npz [--calls 0,1,2,3]"""
import sys
import numpy as np
from pairlib import load, load_weights, qh, obs_for, short, ROOT, HERE, A_ACT

args = [a for a in sys.argv[1:] if not a.startswith("--")]
calls = [0, 1, 2, 3]
if "--calls" in sys.argv:
    calls = [int(c) for c in sys.argv[sys.argv.index("--calls") + 1].split(",")]
cand = load_weights(ROOT / args[0])
HA = np.isin(np.arange(12), A_ACT)
DIRB = {a: (a in (1, 2, 3, 4), a in (6, 7, 8, 9), a in (3, 4, 8, 9), a == 10, a == 11) for a in range(12)}
ZONES = [("START", 0, 200), ("G1", 200, 330), ("BRICKS", 330, 430), ("PIPES", 430, 740), ("G34", 740, 900),
         ("PIT1", 900, 1140), ("MID", 1140, 1290), ("PIT2", 1290, 1424), ("PAIR", 1424, 1545), ("LATE", 1545, 9999)]
dcz = dict(np.load(HERE / "dc_all.npz", allow_pickle=True))


def zone_of(x):
    return next(n for n, a, b in ZONES if a <= x < b)


off = 0
offs = {}
for call in range(4):
    n = len(dict(np.load(HERE / f"cache_{call:03d}.npz"))["rows"])
    offs[call] = off
    off += n
for call in calls:
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    pos = {r: k for k, r in enumerate(rows)}
    qc, _ = qh(cand, obs_for(tr, rows))
    g2 = c["q"].argmax(1)
    gc = qc.argmax(1)
    dc1 = dcz["dc1"][offs[call]:offs[call] + len(rows)]
    ft = z["mario_row_bottom"]
    gnd = z["on_ground"].astype(bool) | ((ft >= 70) & (ft <= 75) & ~z["ascending"].astype(bool))
    print(f"=== call {call} (score {res['score']})")
    for r in res["episodes"]:
        e = r["episode"]
        idx = np.flatnonzero(tr["episode"] == e)
        a_ref_prev, a_c_prev = None, None
        end = None
        for i in idx:
            rec = int(tr["action"][i])
            if tr["random"][i]:
                a_ref_prev = a_c_prev = HA[rec]
                continue
            if i not in pos:  # stack not recorded (start)
                a_ref_prev = a_c_prev = HA[rec]
                continue
            p = pos[i]
            if call != 2 and g2[p] != rec:
                end = ("PREFIX END", i, rec, int(g2[p]), p)
                break
            ca = int(gc[p])
            if ca == rec:
                a_ref_prev, a_c_prev = HA[rec], HA[ca]
                continue
            kind = None
            if DIRB[ca] != DIRB[rec]:
                kind = "MOVE"
            else:
                jr = HA[rec] and (a_ref_prev is False)
                jc = HA[ca] and (a_c_prev is False)
                if gnd[i]:
                    if jr != jc:
                        kind = "NEW JUMP" if jc else "JUMP REMOVED"
                elif z["descending"][i]:
                    pass
                else:
                    if HA[rec] != HA[ca]:
                        kind = "HOLD ADDED" if HA[ca] else "HOLD CUT"
            if kind:
                end = (kind, i, rec, ca, p)
                break
            a_ref_prev, a_c_prev = HA[rec], HA[ca]
        if end is None:
            continue
        kind, i, rec, ca, p = end
        if kind == "PREFIX END":
            continue
        x = int(tr["x_before"][i])
        rel = "before max x" if x < r["max_x"] else "after max x"
        print(f"  ep {e:2d} max {r['max_x']:4d} ({r['end']}): s{tr['step'][i]} x {x} {zone_of(x)} "
              f"{'gnd' if gnd[i] else 'air'} ft {ft[i]} {kind}: rec {short(rec)} -> cand {short(ca)}  d1 {dc1[p]:.0f}; {rel}")
