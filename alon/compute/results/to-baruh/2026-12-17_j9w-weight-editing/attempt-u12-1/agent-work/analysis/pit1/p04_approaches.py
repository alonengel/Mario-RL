"""Every pit-1 approach in calls 0-4, classified (recorded decisions of each call).

For each game that gets beyond pipe 4 (some x_before >= 944):
  * pipe-4 landing L0 = first row with x_before >= 944 whose feet row is at ground level (70-74) after Mario was
    above row 66 (in the air) at some row with x >= 900. Reported: x, dx_prev (speed), A held at the landing
    (a_held_prev), number of Left actions (greedy / random) from x 880 to L0, whether A was pressed while descending
    before L0 (non-A -> A while airborne and dy >= 0).
  * take-offs after L0 until x 1100: A pressed with A released in the previous decision, feet 70-74, and rising
    2 decisions later (feet < row - 3). For each: x0, d = 1100 - x0, recorded a_pref, random?, hold (consecutive A
    decisions), release action, and the landing x (first feet 70-74 after being above row 66).
  * after each hop (take-off with d > 101): A presses while descending (re-press) and whether the hop ended with an
    A-held landing; A-held ground decisions afterwards (F2) and their a_pref.
  * Left actions at x 1060-1110 (ground / air), random actions from L0 to x 1140.
  * outcome: crossed (max_x > 1166 or a ground row beyond 1136) / died in pit 1 (max_x 1100-1140, died).
Writes approaches.txt and approaches.json (one record per approach).
Usage: python p04_approaches.py
"""
import json

import numpy as np

from p1lib import HERE, CALLS, load, SHORT, HOLDS_A, HOLDS_L, apref

recs = []
lines = []
for call in CALLS:
    res, tr, z = load(call)
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"].astype(bool)
    rb = z["mario_row_bottom"]
    ap = apref(tr["q"])
    lines.append(f"\n===================== call {call}")
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero(ep == e)
        if xb[m].max() < 944:
            continue
        # rows from the first x >= 880
        k0 = np.flatnonzero(xb[m] >= 880)[0]
        mm = m[k0:]
        # pipe-4 landing: first ground-level row with x >= 944 after being in the air (row <= 66) at x >= 900
        air_seen = False
        L0k = None
        for k, i in enumerate(mm):
            if xb[i] >= 900 and 0 <= rb[i] <= 66:
                air_seen = True
            if air_seen and xb[i] >= 944 and 70 <= rb[i] <= 74:
                L0k = k
                break
        if L0k is None:
            lines.append(f"-- c{call} e{e}: no pipe-4 landing found (max {r['max_x']})")
            continue
        L0 = mm[L0k]
        pre = mm[:L0k]
        lefts_g = [f"{SHORT[act[i]]}@{xb[i]}" for i in pre if HOLDS_L[act[i]] and not rnd[i]]
        lefts_r = [f"{SHORT[act[i]]}*@{xb[i]}" for i in pre if HOLDS_L[act[i]] and rnd[i]]
        # A pressed while descending before L0 (x >= 944)
        desc_press = []
        for k in range(1, L0k + 1):
            i, ip = mm[k], mm[k - 1]
            if xb[i] >= 940 and HOLDS_A[act[i]] and not HOLDS_A[act[ip]] and 0 <= rb[i] <= 69 and z["dy"][i] >= 0:
                desc_press.append(f"{SHORT[act[i]]}{'*' if rnd[i] else ''}@{xb[i]}({ap[i]:+.2f})")
        # note: the landing row's own action is part of the ground phase
        rec = {"call": call, "ep": e, "max_x": r["max_x"], "end": r["end"], "L0_x": int(xb[L0]),
               "L0_dx": int(xb[L0] - xb[mm[L0k - 1]]) if L0k > 0 else None,
               "L0_Aheld": int(HOLDS_A[act[mm[L0k - 1]]]) if L0k > 0 else None,
               "L0_act": SHORT[act[L0]] + ("*" if rnd[L0] else ""), "L0_apref": float(ap[L0]),
               "lefts_greedy": lefts_g, "lefts_random": lefts_r, "desc_press_before_L0": desc_press}
        # take-offs after L0 until x 1100
        # post[0] = the row before the landing, so that a take-off on the landing row itself (k = 1) is found
        post = m[np.flatnonzero(m == L0)[0] - 1:]
        tk = []
        for k in range(1, len(post) - 2):
            i, ip = post[k], post[k - 1]
            if k == 0:
                continue
            if xb[i] > 1100:
                break
            if not (HOLDS_A[act[i]] and not HOLDS_A[act[ip]] and 70 <= rb[i] <= 74):
                continue
            if not (rb[post[k + 2]] >= 0 and rb[post[k + 2]] < rb[i] - 3):
                continue
            hold, j = 0, k
            while j < len(post) and HOLDS_A[act[post[j]]]:
                hold += 1
                j += 1
            rel = post[j] if j < len(post) else None
            # landing
            high, land, jj = False, None, k + 1
            while jj < len(post):
                ii = post[jj]
                if 0 <= rb[ii] <= 66:
                    high = True
                if high and 70 <= rb[ii] <= 74:
                    land = ii
                    break
                if rb[ii] > 76 or rb[ii] < 0:
                    break
                jj += 1
            # re-presses while descending between release and landing; A held at landing
            represses, aheld_land = [], None
            if rel is not None:
                kr = j
                kl = jj if land is not None else min(len(post) - 1, j + 12)
                for q_ in range(kr + 1, kl + 1):
                    a_, b_ = post[q_], post[q_ - 1]
                    if HOLDS_A[act[a_]] and not HOLDS_A[act[b_]] and 0 <= rb[a_] <= 70:
                        represses.append(f"{SHORT[act[a_]]}{'*' if rnd[a_] else ''}@{xb[a_]}(r{rb[a_]},dy{z['dy'][a_]:+.0f},{ap[a_]:+.2f})")
                if land is not None:
                    aheld_land = int(HOLDS_A[act[post[jj - 1]]])
            # F2 ground decisions after this landing: A held from the previous decision, ground level, until release
            f2 = []
            if land is not None and aheld_land:
                q_ = jj
                while q_ < len(post) and 70 <= rb[post[q_]] <= 74 and HOLDS_A[act[post[q_ - 1]]]:
                    i2 = post[q_]
                    f2.append(f"{SHORT[act[i2]]}{'*' if rnd[i2] else ''}@{xb[i2]}({ap[i2]:+.2f})")
                    if not HOLDS_A[act[i2]]:
                        break
                    q_ += 1
            tk.append({"x0": int(xb[i]), "d": int(1100 - xb[i]), "step": int(st[i]), "apref": float(ap[i]),
                       "random": bool(rnd[i]), "act": SHORT[act[i]], "hold": hold,
                       "release": (SHORT[act[rel]] + ("*" if rnd[rel] else "")) if rel is not None else None,
                       "release_x": int(xb[rel]) if rel is not None else None,
                       "land_x": int(xb[land]) if land is not None else None, "represses": represses,
                       "Aheld_land": aheld_land, "F2": f2,
                       "runup_dx": int(xb[i] - xb[ip])})
        rec["takeoffs"] = tk
        # lefts near the edge and randoms after L0
        rec["lefts_edge"] = [f"{SHORT[act[i]]}{'*' if rnd[i] else ''}@{xb[i]}(r{rb[i]})" for i in post
                             if 1060 <= xb[i] <= 1110 and HOLDS_L[act[i]]]
        rec["randoms_after_L0"] = [f"{SHORT[act[i]]}@{xb[i]}(r{rb[i]})" for i in post if rnd[i] and xb[i] <= 1140]
        crossed = r["max_x"] > 1166 or any(70 <= rb[i] <= 74 and xb[i] >= 1136 for i in post)
        died1 = (not crossed) and r["end"] == "died" and 1095 <= r["max_x"] <= 1145
        rec["outcome"] = "CROSSED" if crossed else ("DIED_PIT1" if died1 else f"OTHER(max {r['max_x']})")
        recs.append(rec)
        lines.append(f"-- c{call} e{e:2d} {rec['outcome']:9s} max {r['max_x']} | landing x {rec['L0_x']} dx {rec['L0_dx']} "
                     f"A-held {rec['L0_Aheld']} act {rec['L0_act']} ({rec['L0_apref']:+.2f}) | lefts before landing "
                     f"{lefts_g} {lefts_r} | A pressed in the pipe-4 descent {desc_press}")
        for t in tk:
            lines.append(f"     take-off x0 {t['x0']} d {t['d']:3d} s{t['step']} {t['act']}{'*' if t['random'] else ''} "
                         f"({t['apref']:+.2f}) run-up dx {t['runup_dx']} | hold {t['hold']} release {t['release']}@{t['release_x']} "
                         f"| land {t['land_x']} A-held {t['Aheld_land']} | re-presses {t['represses']} | F2 {t['F2']}")
        if rec["lefts_edge"]:
            lines.append(f"     Left at x 1060-1110: {rec['lefts_edge']}")
        if rec["randoms_after_L0"]:
            lines.append(f"     random actions after the landing (x <= 1140): {rec['randoms_after_L0']}")

(HERE / "approaches.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
(HERE / "approaches.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
print("\n".join(lines))
