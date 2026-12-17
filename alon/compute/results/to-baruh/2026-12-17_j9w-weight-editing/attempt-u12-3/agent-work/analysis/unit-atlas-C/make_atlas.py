"""Write ATLAS.md from stats.json / extra.json plus hand-written descriptions (from the montages I looked at).
Run from the packet folder: python work/analysis/unit-atlas-C/make_atlas.py"""
import json

import numpy as np

from alib import HERE, NAMES, UNITS

S = json.loads((HERE / "stats.json").read_text())
E = json.loads((HERE / "extra.json").read_text())

# unit: (short label, regime, detects one-liner, confidence, [evidence notes])
D = {
    129: ("overhead blocks + tonic stuck-loop activity", "tonic; LOW 98% (weak), peak HIGH",
          "Mario high in the air under/among floating bricks and ?-blocks (x 300-350, 1400-1700); plus a weak near-constant ~2.4 through the stuck loops",
          "medium (peak) / low (tonic part)",
          ["Top rows: e2 x1574-1686, x 299-344 in 9 episodes (Mario airborne below the ?-block group), one pipe-3 row (e12 x671). Best occlusion patch is in the top band (cloud above the blocks, picture row ~17) in 8/12 rows (20-86%); the rest is spread over blocks and the ground behind Mario.",
           "ep 17 pass: 0 -> 10-16 while Mario is airborne at x 298-344. Reversed frame order keeps 47%, static frames 84% (mildly motion-sensitive).",
           "63% of its activation mass comes from stuck rows only because they are so many: it is on in 99.8% of them, mean 2.39."]),
    335: ("Mario touching the left side of a pipe", "LOW (97%) + pipe bases",
          "Mario standing against the left side of a pipe (pipe 2 x594, pipe 3 x695-722, pipe 4 x881-894); weak (~3) in the stuck loops with Mario at the far-left edge; also the level start (x 0-100)",
          "high (pipe contact)",
          ["Best occlusion patch: pipe lip (row 52) in 5/12 or Mario at the pipe foot (rows 66-73, cols 31-45) in 6/12, removing 21-51%; static/real 0.96 (layout, not motion).",
           "Stuck rows by Mario screen column: 2.97 at col 0-6, 0.35 at col 6-14, 7.9-9.4 when he is back at the pipe (col 24-50).",
           "Counterweight of 349/367 at the pipe foot: the only pipe-base unit in this set that favours R+A+B."]),
    349: ("tall pipe in the centre-right of the screen", "LOW / stuck (100% of LOW)",
          "the lip of a tall pipe at picture row ~50, col ~45-55 (pipe 3/4 whenever the camera is locked in front of them; pipe 2 weaker); 26-33 with Mario at the pipe foot, ~14 after he retreats to the left edge",
          "high",
          ["All 12 top rows: pipe 3 (x 695-722) or pipe 4 (x 888-898) directly in front of Mario. Best occlusion patch = pipe lip (row 52, col 52) in 9/12 rows, removing 34-80%; static/real 1.00 (pure layout).",
           "Weak rows: pipe 2 seen from x 445-541 (4.7-8.7), pipe 4 from the left edge (x 812: 12.0), Mario mid-jump at pipe 3 (x 695: 4.2).",
           "Stuck rows: on in 100% at every Mario screen position (13.96 at col 0-6, 21.1 at col 32-50)."]),
    367: ("tall pipe in the centre (twin of 349)", "LOW / stuck (100% of LOW)",
          "same pipe-lip feature as 349 (r = 0.95), a bit more focused on the lip itself; ~8 in the stuck loops, 15-18 at the pipe foot",
          "high",
          ["Best occlusion patch = pipe lip (row 52, col 38-45) in 11/12 top rows, removing 41-82%; static/real 1.01.",
           "Top rows x 594 (pipe 2), 705-722, 883-896. Stuck rows: 8.2 (Mario at the left edge) vs 11.7 (Mario back at the pipe).",
           "Unlike 349 it slightly favours R+A over R (RA-R +0.13)."]),
    471: ("running at the scroll column (generic)", "HIGH (100% of HIGH)",
          "Mario running right at the scroll-lock column (picture col ~37) over open ground; highest at x 300-335 (first-Goomba approach), 1150-1250, 1500-1600; fades at pipe bases",
          "high (regime) / medium (exact feature)",
          ["Best occlusion patch: ground level just behind Mario (row 66, col 31) in 9/12 top rows, only 19-29% each (distributed).",
           "Direction-of-motion sensitive: reversed frames keep 37%, static frames 79%. Active in 1 of 9383 stuck rows; r = -0.90 with 349.",
           "Less tied to the scroll column than its cluster: non-stuck rows 21.7 at screen col 36-42, 7.7-14.1 elsewhere (e.g. at the level start)."]),
    343: ("airborne + scrolling, peak just past the first Goomba", "HIGH (90%)",
          "Mario high in the air while the screen scrolls, peaking right after he clears the first Goomba (x 327-349); also x ~150 and 1500-1600",
          "medium",
          ["Strongly motion-dependent: static frames keep 21%, reversed order gives -47%. Weakly on (<= 4.2) in 7% of stuck rows.",
           "Best occlusion patch = the cloud at the top centre (row 17, col 31-38) in 12/12 top rows (26-45%): scrolling scenery is a cue; the rest is spread over the ground.",
           "ep 17 pass: 1.7 at x298, 24.4 at x310, 32-35 at x322-333 (Mario over and past the Goomba)."]),
    79: ("running cluster (scroll column + motion)", "HIGH (100%)",
         "Mario running right at the scroll column; same feature as 480/179/234/389 (r 0.98-1.00)",
         "high (regime) / low (what separates it from its twins)",
         ["Best occlusion patches on the ground at/behind Mario (rows 73-80) in 11/12 top rows (17-107%). static 0.51, reversed 0.08.",
          "Non-stuck rows: 19.9 when Mario is at screen col 36-42 vs 3.8-5.7 elsewhere."]),
    170: ("running cluster (scroll column + motion)", "HIGH (100%)",
          "Mario running right at the scroll column (r 0.98-0.99 with 280/102/480/389)",
          "high (regime) / low (distinction)",
          ["Best occlusion: top-centre cloud (6/12) or ground near Mario (5/12), 14-34% each. static 0.69, reversed 0.33.",
           "The only cluster member that disfavours R+A (-0.10) and favours L/L+A."]),
    389: ("running cluster (scroll column + motion)", "HIGH (100%)",
          "Mario running right at the scroll column (r 0.98-0.99 with 179/480/234/79)",
          "high (regime) / low (distinction)",
          ["Best occlusion: ground/hill near and behind Mario (8/12), cloud (2/12), 13-35% each. static 0.67, reversed 0.40.",
           "Output almost flat except L+A+B -0.09."]),
    92: ("running cluster (scroll column + motion)", "HIGH (99%)",
         "Mario running right at the scroll column; top rows on open ground with bushes (x 161-180) and x 349-363",
         "high (regime) / low (distinction)",
         ["Best occlusion: ground ahead of Mario (row 73, col 45) in 6/12 rows, 23-35%. static 0.57, reversed 0.28. r 0.99 with 310/234."]),
    310: ("running cluster, cloud-cued (scroll column + motion)", "HIGH (98%)",
          "Mario running right at the scroll column; like 343 it is keyed on the top-centre cloud at x 333-349",
          "high (regime) / low (distinction)",
          ["Best occlusion = top-centre cloud (row 17, col 31) in 8/12 top rows (26-38%). static 0.36, reversed -0.26 (most direction-selective of the cluster). r 0.99 with 92, 0.94 with 343."]),
    411: ("airborne beside floating bricks", "HIGH (69%)",
          "Mario in the air at the height of floating brick/?-block rows, right next to them (x 244-367, 1210-1360)",
          "medium",
          ["Not motion-driven (static 1.27): a layout feature. Best occlusion patch mid-height right of Mario (row 52, col 38-45) in 7/12, only 15-45% (diffuse over the bricks).",
           "0 at the level start and in the 600-900 pipe zone; drops to 0.6 when A has been held >= 9 decisions (7.6 with no A held)."]),
    213: ("bush on the ground ahead", "HIGH (77%)",
          "a bush (white-topped bump on the ground) 15-22 px ahead of Mario while he runs/jumps (x 130-191, 807-810, 1658)",
          "medium",
          ["Occluding the bush patch (row 73, col 45-59) removes 68-97% in 9/12 top rows (zoom img/z213_top.png).",
           "Motion-dependent (static 0.13, reversed -0.11). Mostly early level (bins 0-200) and x 1000-1050."]),
    227: ("airborne with an enemy just ahead/below", "HIGH (82%)",
          "Mario airborne (often with A held long) with a Goomba on the ground just ahead or below: first Goomba (x 290-299), Goombas between pipes 3-4 (x 776-792) and after pipe 4 (x 954-968)",
          "medium",
          ["Best occlusion patch at ground level at/just ahead of Mario (rows 66-80, cols 38-45) in 10/12 top rows, removing 39-142%.",
           "Motion-dependent (static 0.37, reversed -0.49). Mean 13.9 (91% on) when A has been held >= 9 decisions vs 6.5 with no A held.",
           "ep 17 pass: 16-24 at x 286-310 (over the Goomba); ep 8 death: 6-15 during the early jump (x 194-266), 0 afterwards."]),
    429: ("first-Goomba approach scene (hill cue)", "HIGH (76%)",
          "Mario at the scroll column (only fires at screen col 36-42) approaching the first Goomba, x 255-310 (also 1200-1250, 1500-1600), mostly airborne; keyed on the small hill just behind Mario",
          "medium",
          ["Best occlusion patch = small hill top (row 66, col 31) in 9/12 top rows (41-65%), the ground below it in 2/12 (>100%).",
           "Largest activations in this set (max 62). Motion-dependent (static 0.32, reversed 0.37).",
           "ep 17 pass: 46-56 at x 274-310 (airborne approach); ep 8 death: 37-38 at x 230-266."]),
    15: ("first-Goomba scene (left-bush cue)", "HIGH (68%)",
         "the same x 269-314 scene as 429 (also x 1238-1244), keyed on the bush at the far-left of the ground (picture col ~10) and the hill",
         "medium-low",
         ["Best occlusion patch = far-left ground/bush (row 73, col 10) in 6/12 top rows (39-53%): a scenery 'place' cue rather than the Goomba itself. r 0.90 with 429.",
          "Motion-dependent: reversed order kills it (-0.06), static 0.68."]),
    89: ("high long jump (A held) while scrolling", "HIGH (58%)",
         "Mario high in a long-held jump at the scroll column, mostly between pipes 3 and 4 over the hill/Goombas (x 748-818), also x 1610, 349, 191",
         "medium-low",
         ["Mean 10.8 (90% on) when A has been held >= 9 decisions vs 4.6 (56%) with no A held.",
          "Best occlusion patch at Mario / just below him (rows 66-73, cols 31-38) in 9/12 top rows; motion-dependent (static 0.16)."]),
    370: ("drop ahead/below: pit edge, pipe top", "MID/HIGH (34% of HIGH)",
          "Mario at the scroll column with a drop ahead or below: running to the first pit (x 1000-1110, ~14 at the edge), standing on/leaving the top of pipes 3/4 (x 733-749, 933-935); also x 50-100",
          "low-medium",
          ["Occlusion mixed: the pipe under Mario (row 52, col 38-45), far-left ground (col 10), a cloud; best patch removes 34-120%.",
           "ep 26: 5-14 while Mario runs to the pit holding A (R+A+B x 1007-1110), then falls in at x 1122."]),
    329: ("pipe-2 approach place cell (cloud cue)", "LOW-ish (pipe-2 stalls)",
          "the screen at the pipe-2 approach (x 575-621): a cloud at the top centre (row ~17, col ~45) is the decisive cue",
          "medium",
          ["Occluding that cloud patch removes 43-103% in 11/12 top rows; static 0.45.",
           "65% of its activation mass is in LOW rows (pipe-2 stalls of died episodes e2, e10, e6, e12, e26, e22); none in the stuck loops."]),
    510: ("start screen / Mario low-left with A released", "rare (start of level)",
          "the level-start screen (camera at 0, Mario at the far left next to the big hill, x 0-103) and Mario low on the left half near pipe 1 (x 395-435); 80% of its active rows had no A in the previous decision",
          "medium",
          ["Occlusion: ground right of the big hill (row 73, col 31) or a cloud (row 24, col 45) in 10/12 rows, each removing 79-204%; not motion-driven (static 0.99)."]),
    298: ("pit under Mario (+ start screen)", "rare (events)",
          "a pit at/under Mario: ramps up as Mario walks to the pit edge and maxes (33-40) while he falls in (ep 17 x1387-1410, ep 26 x1122); secondary ~9 response to the start screen (x 0-111)",
          "medium (two modes)",
          ["ep 17: 3.3 at x1387 (Qmax 80) -> 11.8 at x1401 -> 24.6 at x1410 -> 39-40 while falling (Qmax < 0); the net kept choosing R+B.",
           "Start rows: best occlusion = ground right of the hill (row 73, col 31) in 8/12 (86-103%); pit rows: the HUD score area (row 10, col 17-24, 24-40%) - odd, low confidence. static 0.99."]),
    26: ("high ?-block up-right of Mario", "rare (HIGH)",
         "a high ?-block (8 blocks up, picture row ~31, col ~59) up and right of Mario: x 279-298 (above the first Goomba), 1226-1228, 1690",
         "medium-high (location)",
         ["Best occlusion patch = that ?-block (row 31, col 59-66) in 10/12 top rows (47-61%); prefers static frames (static/real 1.95), reversed 0.13.",
          "ep 8 death: 3.0 at x282, 11.1 at x292 (pushing against R+A+B in the last decisions)."]),
}


def top_bins(o, mkey, nkey, k=6):
    xb = [b for b in o["xbins"] if b[nkey] >= 3 and b[mkey] is not None]
    mx = max(b[mkey] for b in xb)
    top = sorted([b for b in xb if b[mkey] >= 0.3 * mx], key=lambda b: -b[mkey])[:k]
    top.sort(key=lambda b: b["bin"])
    return top


def fmt_xbins(o, k=6):
    top = top_bins(o, "mean", "n", k)
    parts = []
    for b in top:
        s = f"{b['bin']}: {b['mean']:.1f}"
        if b["n_stuck"] > 0.5 * b["n"]:
            s += f" (n{b['n']}, {b['n_stuck']} stuck)"
        elif b["n"] < 20:
            s += f" (n{b['n']})"
        parts.append(s)
    out = " | ".join(parts)
    top2 = top_bins(o, "mean_nonTO", "n_nonTO", k)
    if [b["bin"] for b in top2] != [b["bin"] for b in top]:
        out += "; outside the time-out episodes: " + " | ".join(
            f"{b['bin']}: {b['mean_nonTO']:.1f}" + (f" (n{b['n_nonTO']})" if b["n_nonTO"] < 20 else "") for b in top2)
    return out


def cells(lst, signed_idx=None):
    out = []
    for c in lst:
        r, cc, v = c[0], c[1], c[2]
        s = f"({r},{cc}) {v:+.2f}" if signed_idx is None else f"({r},{cc}) {v:.2f} [{c[signed_idx]:+.2f}]"
        out.append(s)
    return ", ".join(out)


def table_row(u):
    o, lab = S[str(u)], D[u]
    fav = ", ".join(f"{n} {c:+.2f} ({v:+.1f})" for n, c, v in o["fav"])
    dis = ", ".join(f"{n} {c:+.2f} ({v:+.1f})" for n, c, v in o["dis"])
    return (f"| {u} | {lab[1]} | {100 * o['f_all']:.0f} / {100 * o['f_low']:.0f} / {100 * o['f_high']:.0f} | "
            f"{o['mean_act']:.1f} / {o['max_act']:.1f} | {lab[0]} | {lab[3]} | {fav} | {dis} |")


L = []
P = L.append
P("# Unit atlas C: 22 hidden units of Linear 7 (baseline call 000)")
P("")
P("Analyst: unit-atlas-C. Data: `log/calls/000/trace.npz` (13143 rows), conv features `work/cache/feat_000.npz` (13053 rows), "
  "`base.npz`. No game play, no fitting, no weight edits. All numbers come from `stats.json` / `extra.json` (scripts in this folder).")
P("")
P("**Definitions.** LOW = Qmax <= 5 (10526 rows), HIGH = Qmax > 50 (2056), MID = the rest (561). *Stuck rows* = rows of the 5 time-out "
  "episodes (3, 4, 15, 24, 28) after their last gain in max x (9383 rows; Mario's estimated screen column is < 14 in 99% of them, i.e. "
  "the retreat-to-the-left-edge loop). *Scroll column*: estimated Mario picture column = (x - max(0, running max x - 112)) * 84/256 "
  "(checked on pictures to about 2 px); while scrolling it is ~37. "
  "*Mass cells*: W7[u] reshaped to (64,7,7); per cell sum_c |w| * mean feature over the rows where u is active "
  "(bracket = signed sum_c w * mean feature, i.e. the cell's mean contribution to the pre-activation). *Drive cells*: sum_c w * "
  "(mean feature when active - mean feature when inactive), i.e. what turns it on. Cell (r,c) sees picture rows 8r..8r+35 and "
  "cols 8c..8c+35 (centre 8r+17.5, 8c+17.5); Mario's scroll column ~37 lies in cells c=2-4, the ground top (row ~72) in r=5-6.")
P("")
P("**Probes** (forward passes of the frozen conv stack on the recorded inputs of each unit's 12 top rows): *occlusion* = a 7x7-pixel "
  "patch (12x12 grid) set to sky grey 137 in all 4 pictures; 'best patch' = the one that lowers the pre-activation most, given as "
  "picture (row, col) of its centre and the fraction removed (caveat: grey on the ground looks like a gap). *Motion*: static = 4 "
  "copies of the newest picture, reversed = pictures in reverse time order; reported as pre-activation ratio to the real input. "
  "*Output*: centered W9 column (W9[:,u] - mean over actions); 'x act' = column x mean activation when active. *Flips*: share of "
  "the unit's active, non-random rows where removing h_u * W9[:,u] from Q changes the argmax (a statistic on recorded Q, not an "
  "edit); in LOW rows the top-2 Q gap is only ~0.05, so small columns flip many decisions there.")
P("")
P("Images (all looked at): `img/u<unit>.png` = 12 top rows (rows 1-2), 6 weak rows (row 3), summary (row 4: mean of top-50 "
  "pictures, mean occlusion drop, drive map, mass map, x profile with stuck share in red, centered W9 column). Red box = best "
  "occlusion patch, orange = second, blue = patch whose occlusion raises the unit; yellow tick = estimated Mario column; label "
  "s = static/real ratio. `img/z<unit>_top.png` = zoomed crops with per-patch occlusion heat (red lowers, blue raises). "
  "`img/seq_e17_20_35.png` = the ep 17 first-Goomba pass. Full x-bin table: `xbins.tsv`; raw numbers: `stats.txt`, `extra.txt`.")
P("")
P("## Summary table")
P("")
P("f = firing rate in % (all / LOW / HIGH); act = mean when active / max; favours / disfavours = centered W9 value (value x mean act).")
P("")
P("| unit | regime | f all/LOW/HIGH % | act mean/max | detects (short) | conf | favours | disfavours |")
P("|---|---|---|---|---|---|---|---|")
for u in UNITS:
    P(table_row(u))
P("")
P("## Cross-unit observations")
P("")
P("- **Two families.** Pipe/stuck units 349, 367 (on in 100% of LOW rows) plus 335 and the tonic 129, versus the running family "
  "471, 79, 170, 389, 92, 310 (on in 98-100% of HIGH rows, 0-0.4% of LOW). The running units need Mario at the scroll column "
  "(non-stuck rows: 79/170/389/92/310 give 16-20 at screen col 36-42 vs 4-6 elsewhere; 471 21.7 vs 8-14) and frame motion "
  "(static frames keep 36-79%); in the stuck loop the camera is locked and Mario stands at the left edge, so each of them is active "
  "in at most 2 of the 9383 stuck rows.")
P("- **Pipe stall mechanism (this set).** At a tall-pipe foot 349 (R+A+B -1.05 x 26-33 = -27 to -35) and 367 (-0.73 x 15-18 = -11 "
  "to -13) overwhelm 335 (+0.16 x 20 = +3); in the retreat loop they still give about -14.7 and -6.0 on R+A+B (349/367 at 14/8) "
  "while 129/335 add -0.3/+0.5. 349 and 367 do not care where Mario is (pure layout, no motion), so they stay on as long as the "
  "camera shows the pipe.")
P("- **Place cells keyed on scenery.** Several HIGH units are driven by background landmarks rather than by enemies: 429 (small hill "
  "behind Mario) and 15 (far-left bush) at the first-Goomba approach x 255-314, 329 (a cloud) at the pipe-2 approach, 343/310/129 "
  "(the cloud at the top centre around x 330-350), 510/298 (start screen). Their x profiles are therefore sharp and level-specific.")
P("- **Motion** (median static/real over the 12 top rows). Motion-driven (< 0.4): 343, 310, 213, 227, 429, 89; partially "
  "(0.45-0.85): 471, 79, 170, 389, 92, 15, 370, 329, 129. Pure layout (~1 or more): 349, 367, 335, 411, 510, 298, 26 (26 is "
  "even twice as strong on static frames).")
P("- **A-held related.** 227 (favours R+A, i.e. keep A) and 89 (favours R+B over R+A, i.e. release A) both grow when A has been held "
  ">= 9 decisions (13.9 and 10.8 vs 6.5 and 4.6 without A). 411 is nearly off in that case. 510 is active mostly when A was released.")
P("- **Pits.** 298 ramps up over the 5 decisions before Mario falls into the second pit (ep 17) and favours R+A (+0.31) / disfavours R+B "
  "(-0.22) but was outweighed; 370 is on at the first pit edge (ep 26) and favours L+A, disfavours R+B/R+A.")
P("- **Size of effects.** Columns of the running family are small (|col| <= 0.10) but activations are 20-48, so each moves single "
  "actions by ~1-2 Q units in HIGH rows (median top-2 gap there 0.8-1.1). Their common (mean over actions) component is large and "
  "positive (+0.13 to +0.24 x 20-22 = +2.9 to +5.2 on all Q), i.e. they carry the value level, not the choice.")
P("")
P("## Per-unit sections")
for u in UNITS:
    o, e, lab = S[str(u)], E[str(u)], D[u]
    P("")
    P(f"### Unit {u}: {lab[0]} ({lab[1]}; confidence {lab[3]})")
    P(f"- **Firing**: all {100 * o['f_all']:.1f}% (n {o['n_active']}, {o['n_eps_active']} episodes) | LOW {100 * o['f_low']:.1f}% | "
      f"MID {100 * o['f_mid']:.1f}% | HIGH {100 * o['f_high']:.1f}%. When active: mean {o['mean_act']:.2f}, p90 {o['p90_act']:.2f}, "
      f"max {o['max_act']:.2f} (mean in LOW {o['mean_act_low']:.2f}, in HIGH {o['mean_act_high']:.2f}). Bias b7 {o['b7']:+.3f}.")
    P(f"- **Where (mean act per 50-x bin, all rows)**: {fmt_xbins(o)}. Activation mass: stuck rows {100 * o['mass_frac_stuck']:.0f}%, "
      f"time-out episodes {100 * o['mass_frac_timeout']:.0f}%, LOW {100 * o['mass_frac_low']:.0f}%, HIGH {100 * o['mass_frac_high']:.0f}%. "
      f"corr with Qmax {o['corr_qmax']:+.2f}, with x-speed {o['corr_dx_next']:+.2f}, with Mario screen col {o['corr_scrcol']:+.2f}.")
    P(f"- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: {cells(o['mass_top'], 3)}; drive + {cells(o['drive_pos'])}; "
      f"drive - {cells(o['drive_neg'])}. Occlusion best patch (median of 12 top rows) at picture row {e['occ_best_row_med']:.0f}, col "
      f"{e['occ_best_col_med']:.0f} (Mario col {e['occ_best_dcol_mario_med']:+.0f}), removes {100 * e['occ_best_frac_med']:.0f}%. "
      f"Motion: static/real {e['static_ratio_med']:.2f}, reversed/real {e['rev_ratio_med']:.2f}.")
    P(f"- **Detects**: {lab[2]}.")
    col = np.array(o["col"])
    fl = ", ".join(f"{k.split('<-')[0]} instead of {k.split('<-')[1]} {n}" for k, n in o["flips"][:2])
    P(f"- **Output**: centered W9 favours {', '.join(f'{n} {c:+.2f} (x act {v:+.2f})' for n, c, v in o['fav'])}; disfavours "
      f"{', '.join(f'{n} {c:+.2f} (x act {v:+.2f})' for n, c, v in o['dis'])}. R+A+B-R+B {o['RAB_minus_RB']:+.2f}, "
      f"R+A-R {o['RA_minus_R']:+.2f}, L+A+B-R+A+B {o['LAB_minus_RAB']:+.2f}; common shift {o['w9_mean']:+.3f} x act "
      f"({o['value_shift_mean_act']:+.2f}). Flips {100 * o['flip_frac']:.0f}% of its active policy rows ({fl}).")
    for n in lab[4]:
        P(f"- {n}")
    P(f"- Images: `img/u{u}.png`" + (f", `img/z{u}_top.png`" if (HERE / 'img' / f'z{u}_top.png').exists() else "") + ".")
(HERE / "ATLAS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("lines", len(L))
