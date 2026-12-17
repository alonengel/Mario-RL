"""Markdown classification table of every pit-1 approach in calls 0-4 (from approaches.json + recorded traces), and a
rough no-brake landing estimate.

Columns: game | greedy brakes on/over pipe 4 (x 898-965 before the landing) | landing x / dx / A held | hop (x, d,
recorded a_pref, random?) | A re-pressed in the hop's air | A-held landing -> F2 ground decisions (max a_pref) |
first ground take-off with d <= 101 (d, hold, release) | Left at x 1060-1110 | random actions involved | outcome | cause.
No-brake estimate: landing_est = x(first brake) + n * dx(before the first brake), n = decisions from the first brake to
the recorded landing (Left changes only the horizontal speed in the air; the vertical path is unchanged as long as A is
kept, which holds for the L+A -> R+A / R+A+B / A replacements).
Usage: python p27_table.py -> table.md
"""
import json
import re

import numpy as np

from p1lib import HERE, load, HOLDS_L

recs = json.loads((HERE / "approaches.json").read_text())
dup = {(2, e) for e in (1, 6, 9, 13, 17, 24)}
lines = ["| game | brakes p4 | landing x / dx / A held | hop (x, d, a_pref) | air re-press | A-held landing, F2 ground rows (max a_pref) | "
         "long-jump take-off d / hold / release | Left at edge | random | outcome | cause | no-brake landing est. |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
cur = None
for rec in recs:
    call, e = rec["call"], rec["ep"]
    if call != cur:
        res, tr, z = load(call)
        cur = call
    m = np.flatnonzero(tr["episode"] == e)
    xb, act, rnd = tr["x_before"][m], tr["action"][m], tr["random"][m].astype(bool)
    rb = z["mario_row_bottom"][m]
    kL = np.flatnonzero(xb == rec["L0_x"])[0]
    # braking above ground level only (on the pipe top or in the air); walk-backs at the pipe-4 base are excluded
    brakes = [k for k in range(kL) if 898 <= xb[k] <= 965 and HOLDS_L[act[k]] and not rnd[k] and 0 <= rb[k] <= 66]
    est = ""
    if brakes:
        k0 = brakes[0]
        dx0 = xb[k0] - xb[k0 - 1] if k0 > 0 else 12
        est = str(int(xb[k0] + (kL - k0) * max(dx0, 0)))
    hops = [t for t in rec["takeoffs"] if t["d"] > 101]
    lj = next((t for t in rec["takeoffs"] if t["d"] <= 101), None)
    hop_s = "; ".join(f"{t['x0']}, {t['d']}, {t['apref']:+.2f}{' RANDOM' if t['random'] else ''}" for t in hops) or "-"
    rep = "; ".join(", ".join(t["represses"]) for t in hops if t["represses"]) or "-"
    f2 = []
    for t in hops:
        if t["Aheld_land"]:
            vals = [float(re.search(r"\(([-+0-9.]+)\)", s).group(1)) for s in t["F2"]]
            f2.append(f"yes at {t['land_x']}, {len(vals)} rows (max {max(vals):+.1f})" if vals else f"yes at {t['land_x']}")
        elif t["land_x"]:
            f2.append(f"no (landed {t['land_x']})")
    lj_s = f"{lj['d']} / {lj['hold']} / {lj['release']}" if lj else "-"
    rands = ", ".join(rec["randoms_after_L0"]) if rec["randoms_after_L0"] else "-"
    ledge = ", ".join(rec["lefts_edge"]) if rec["lefts_edge"] else "-"
    out = rec["outcome"].replace("DIED_PIT1", "**died**").replace("CROSSED", "crossed")
    if rec["outcome"] == "DIED_PIT1":
        if any(t["random"] for t in hops) or (lj and lj["random"]):
            cause = "random hop + F2"
        elif hops:
            cause = "hop + F2"
        elif lj and lj["release"] and lj["release"].endswith("*"):
            cause = "random cut of the long jump"
        else:
            cause = "?"
    else:
        if hops and any(t["Aheld_land"] for t in hops):
            cause = "hop + F2, saved by a random release" if any("*" in s for t in hops for s in t["F2"]) or \
                any(r.startswith("R@") or r.startswith("U@") for r in rec["randoms_after_L0"]) else "hop + F2, survived"
        elif hops:
            cause = "hop, landed A-released, long jump"
        else:
            cause = "long jump"
    tag = " (= c1)" if (call, e) in dup else ""
    lines.append(f"| c{call} e{e}{tag} | {len(brakes)} | {rec['L0_x']} / {rec['L0_dx']} / {'yes' if rec['L0_Aheld'] else 'no'} | "
                 f"{hop_s} | {rep} | {'; '.join(f2) or '-'} | {lj_s} | {ledge} | {rands} | {out} | {cause} | {est} |")
(HERE / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
