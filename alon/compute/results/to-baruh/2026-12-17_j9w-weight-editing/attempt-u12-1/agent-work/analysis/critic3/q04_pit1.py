"""Every pipe-4 crossing -> pit-1 approach in calls 0-5 (recorded decisions), classified as in pit1/p04_approaches.py
(own copy, outputs in this folder), plus the step-4 view:
  * brakes = recorded Left (greedy or random) with Mario on top of / above pipe 4 (x 898-965, feet row <= 66) before
    the landing; for every call also the number of rows where try4 vetoes a Left that try4-without-U12 would choose
    (on the recorded observation: counterfactual for calls 0-4, on-policy for call 5);
  * landing x / speed / A held; take-offs until x 1100 (x0, d = 1100 - x0, random?, hold, release);
  * A-held landing and F2 run after a hop; random actions after the landing; outcome.
Writes out_q04_pit1.txt and q04_pit1.json.
Usage: python work/analysis/critic3/q04_pit1.py"""
import json

import numpy as np

from q00_lib import HERE, load, full_rows, SH, HA, HL, apref, edit_term

recs, lines = [], []
for call in range(6):
    res, tr, z = full_rows(call)
    d = load(call)
    q4 = d["Q_try4"].astype(np.float64)
    g4 = q4.argmax(1)
    g_no12 = (q4 - edit_term(d, "U12")).argmax(1)
    veto_row = {d["rows"][i] for i in np.flatnonzero(HL[g_no12] & ~HL[g4])}
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"].astype(bool)
    rb = z["mario_row_bottom"]
    ap = apref(tr["q"])
    lines.append(f"\n===================== call {call}")
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero(ep == e)
        if xb[m].max() < 944:
            continue
        k0 = np.flatnonzero(xb[m] >= 880)[0]
        mm = m[k0:]
        air_seen, L0k = False, None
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
        brk = [i for i in pre if 898 <= xb[i] <= 965 and 0 <= rb[i] <= 66]
        brakes_g = [f"{SH[act[i]]}@{xb[i]}" for i in brk if HL[act[i]] and not rnd[i]]
        brakes_r = [f"{SH[act[i]]}*@{xb[i]}" for i in brk if HL[act[i]] and rnd[i]]
        vetoes = [f"{SH[act[i]]}@{xb[i]}" for i in brk if i in veto_row and not rnd[i]]
        rec = {"call": call, "ep": e, "max_x": r["max_x"], "end": r["end"], "L0_x": int(xb[L0]),
               "L0_dx": int(xb[L0] - xb[mm[L0k - 1]]) if L0k > 0 else None,
               "L0_Aheld": int(HA[act[mm[L0k - 1]]]) if L0k > 0 else None,
               "brakes_greedy": brakes_g, "brakes_random": brakes_r, "u12_vetoes": vetoes}
        post = m[np.flatnonzero(m == L0)[0] - 1:]
        tk = []
        for k in range(1, len(post) - 2):
            i, ip = post[k], post[k - 1]
            if xb[i] > 1100:
                break
            if not (HA[act[i]] and not HA[act[ip]] and 70 <= rb[i] <= 74):
                continue
            if not (rb[post[k + 2]] >= 0 and rb[post[k + 2]] < rb[i] - 3):
                continue
            hold, j = 0, k
            while j < len(post) and HA[act[post[j]]]:
                hold += 1
                j += 1
            rel = post[j] if j < len(post) else None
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
            represses, aheld_land = [], None
            if rel is not None:
                kl = jj if land is not None else min(len(post) - 1, j + 12)
                for q_ in range(j + 1, kl + 1):
                    a_, b_ = post[q_], post[q_ - 1]
                    if HA[act[a_]] and not HA[act[b_]] and 0 <= rb[a_] <= 70:
                        represses.append(f"{SH[act[a_]]}{'*' if rnd[a_] else ''}@{xb[a_]}(r{rb[a_]},{ap[a_]:+.2f})")
                if land is not None:
                    aheld_land = int(HA[act[post[jj - 1]]])
            f2 = []
            if land is not None and aheld_land:
                q_ = jj
                while q_ < len(post) and 70 <= rb[post[q_]] <= 74 and HA[act[post[q_ - 1]]]:
                    i2 = post[q_]
                    f2.append(f"{SH[act[i2]]}{'*' if rnd[i2] else ''}@{xb[i2]}({ap[i2]:+.2f})")
                    if not HA[act[i2]]:
                        break
                    q_ += 1
            tk.append({"x0": int(xb[i]), "d": int(1100 - xb[i]), "step": int(st[i]), "apref": float(ap[i]),
                       "random": bool(rnd[i]), "act": SH[act[i]], "hold": hold,
                       "release": (SH[act[rel]] + ("*" if rnd[rel] else "")) if rel is not None else None,
                       "release_x": int(xb[rel]) if rel is not None else None,
                       "land_x": int(xb[land]) if land is not None else None, "represses": represses,
                       "Aheld_land": aheld_land, "F2": f2})
        rec["takeoffs"] = tk
        rec["randoms_after_L0"] = [f"{SH[act[i]]}@{xb[i]}(r{rb[i]})" for i in post if rnd[i] and xb[i] <= 1140]
        rec["randoms_p4"] = [f"{SH[act[i]]}@{xb[i]}(r{rb[i]})" for i in mm[:L0k + 1] if rnd[i] and xb[i] >= 880]
        crossed = r["max_x"] > 1166 or any(70 <= rb[i] <= 74 and xb[i] >= 1136 for i in post)
        died1 = (not crossed) and r["end"] == "died" and 1095 <= r["max_x"] <= 1145
        rec["outcome"] = "CROSSED" if crossed else ("DIED_PIT1" if died1 else f"OTHER(max {r['max_x']})")
        hop = [t for t in tk if t["d"] > 101]
        rec["first_takeoff_d"] = tk[0]["d"] if tk else None
        rec["hop"] = bool(hop)
        rec["hop_random"] = bool(hop and hop[0]["random"])
        recs.append(rec)
        lines.append(f"-- c{call} e{e:2d} {rec['outcome']:9s} max {r['max_x']} | landing x {rec['L0_x']} dx {rec['L0_dx']} "
                     f"A-held {rec['L0_Aheld']} | brakes {len(brakes_g)} greedy {brakes_g} random {brakes_r} | "
                     f"U12 vetoes on the recorded obs {len(vetoes)} {vetoes} | randoms x880-landing {rec['randoms_p4']}")
        for t in tk:
            lines.append(f"     take-off x0 {t['x0']} d {t['d']:3d} s{t['step']} {t['act']}{'*' if t['random'] else ''} "
                         f"({t['apref']:+.2f}) | hold {t['hold']} release {t['release']}@{t['release_x']} "
                         f"| land {t['land_x']} A-held {t['Aheld_land']} | re-presses {t['represses']} | F2 {t['F2']}")
        if rec["randoms_after_L0"]:
            lines.append(f"     random actions after the landing (x <= 1140): {rec['randoms_after_L0']}")

# summary per call
lines.append("\n===================== summary per call")
lines.append("call | approaches | greedy brakes >=2 | landing median | landing >= 985 | hops (net / random) | died pit 1")
for call in range(6):
    rr = [r for r in recs if r["call"] == call]
    if not rr:
        continue
    nb2 = sum(len(r["brakes_greedy"]) >= 2 for r in rr)
    lx = [r["L0_x"] for r in rr]
    hops_net = sum(r["hop"] and not r["hop_random"] for r in rr)
    hops_rnd = sum(r["hop"] and r["hop_random"] for r in rr)
    died = [r["ep"] for r in rr if r["outcome"] == "DIED_PIT1"]
    lines.append(f"{call} | {len(rr)} | {nb2} | {np.median(lx):.0f} | {sum(x >= 985 for x in lx)} | {hops_net} / {hops_rnd} | "
                 f"{len(died)} {died}")
(HERE / "out_q04_pit1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
(HERE / "q04_pit1.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
print("\n".join(lines))
