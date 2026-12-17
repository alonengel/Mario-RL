"""Assemble ATLAS.md from the computed statistics (stats.json, stats2.json, situations.json, scroll_split.json) and the
hand-written per-unit interpretations below (written after looking at the montages in img/)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s1 = json.loads((HERE / "stats.json").read_text())
s2 = json.loads((HERE / "stats2.json").read_text())
sit = json.loads((HERE / "situations.json").read_text())
scr = json.loads((HERE / "scroll_split.json").read_text())
UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]

# ---------------------------------------------------------------- hand-written interpretation (after viewing montages)
D = {
    446: dict(
        grp="TONIC", conf="high (tonic value unit) / medium (modulators)",
        short="always-on tonic unit (44-82); higher when running fast / under blocks, lower near pipes 1-3 and in the x611 loop",
        ctx="On in every row. Speed profile (non-stuck): 48.5 moving left, 52.3 standing, 63.7 at >8 px/decision; corr(h,Qmax) 0.74. "
            "Lowest at pipes 1-2 (x450-600 bins 47.6-53.2) and in the x611 loop (50.2) but 57.1 in the x812 loop, so the two "
            "retreat loops differ by ~7 units of this big unit.",
        look="Positive contribution in all but one cell (S>0 in 48/49 cells): a whole-screen detector, not an object detector. "
             "What lifts it from ~50 to 60+ (top vs bottom quartile) is the bottom-right ground (6,5) +2.3, (6,4) +1.4.",
        mont="Top rows: running under the ?-blocks/bricks (e23 x382 81.7, e2 x1301 81.2, e2 x1574 80.0, e25 x417, e15 x377). "
             "Weak rows: x611 loop (49.3-49.9) and e10 x486 44.0 / e22 x594 46.7 next to pipes 1-2. (Its ON-OFF and D panels "
             "are meaningless: it is never off; use `img/u446_mod.png`, whose top/bottom quartiles are mostly the x812 vs x611 loops.)",
        out="Large constant push to the right-run actions; R+A+B minus L+A+B = +0.172 per unit, so its swing 50 -> 60 adds +1.7 to R+A+B over L+A+B. "
            "Contributes -8.8 to Q[L+A+B]-Q[R+A+B] in LOW rows (the biggest counterweight to 322 among these 22 units) and +2.8 to Q[R+A+B]-Q[R+B] in HIGH rows."),
    463: dict(
        grp="LOW", conf="medium-high",
        short="Mario stopped or hopping in front of an obstacle (pipe base, pipes 1-4); on in all LOW rows",
        ctx="Speed (non-stuck): 12.9 moving left, 14.1 standing, 8.4 slow, 4.5 medium, 0.6 fast. Pipe distance (non-stuck): 13.4 at a "
            "pipe base (0-4 px) vs 0.5-0.9 when the next pipe is >120 px ahead. Also weakly on at the episode start (x<100, ~0.4).",
        look='(5,2)/(5,3)/(5,4) = pipe foot and Mario in front of it; the bottom-row mass is negative (S -1.5..-4.7 at (6,0)-(6,3)).',
        mont="Top rows: Mario hopping at the left side of a pipe: e5 x894 34.8 and e24 x886 33.6 (pipe 4), e26 x695, e24 x722, e17 x718, "
             "e18 x722 (pipe 3), e23 x434 (pipe 1), e2 x1220/x1690 (blocks). Weak rows: the x611 loop (6.7-7.0).",
        out="Unlike 322/379 it pushes TOWARD R+A+B (+0.413 centered): -4.8 on Q[L+A+B]-Q[R+A+B] in LOW rows, partly cancelling 322 (+8.0) and 379 (+3.0)."),
    322: dict(
        grp="LOW", conf="high",
        short="Mario blocked at the foot of a tall pipe (3/4), screen static; ~15 in both retreat loops",
        ctx="corr(h,Qmax) -0.93. Pipe distance (non-stuck): 12.6 at the base -> 9.8 -> 9.0 -> 5.8 -> 0.1 (>120 px). "
             "Loops: 15.2 (x611) and 14.4 (x812); 88% of its activation mass is in stuck rows. Off while running (HIGH 7%).",
        look='4th on-driver (2,3) +2.6. Together: the centre-bottom where the tall pipe stands when Mario is at its foot (or at the left edge after retreating) plus the sky above the pipe top.',
        mont="Top rows: e26 x693 32.7, e17 x721, e24 x722, e28 x718, e18 x722, e3/e4/e5 x722 (~25), e5 x894, e24 x886 = Mario at the foot of "
             "pipe 3 or 4. Weak: e23 x434 6.2 (short pipe 1), e6 x578 0.2, loops ~14.",
        out="Main retreat driver here: L+A+B minus R+A+B = +0.539 per unit (+7.8 at mean act); +8.0 on Q[L+A+B]-Q[R+A+B] averaged over LOW rows "
            "(all 512 units together: +2.6)."),
    379: dict(
        grp="LOW", conf="medium",
        short="slow/static scene with a tall pipe 0-80 px ahead (pipe 3/4 zone); weaker sibling of 322",
        ctx="On in 99.7% of LOW rows; ~9.6 (x611 loop) and 11.2 (x812 loop); flat in pipe distance inside the loops. In LOW it is off in only "
            "28 rows, 26 of them running fast into pipe 2 (e26 x592, e22 x589, v 10-12).",
        look='Diffuse (no on-driver above +1.6); per-row maxima often in the sky above/left of the pipe.',
        mont="Top rows: e5 x894 17.8, e17 x872 17.3, e26 x693, e17 x828, e4 x710, e5 x818, e18 x715, e24 x897: Mario standing or hopping "
             "a little in front of pipe 3/4. Weak: loops / pipe-4 base (8.8-9.1), e10 x499/x555 (~3.8).",
        out="+3.0 on Q[L+A+B]-Q[R+A+B] in LOW rows."),
    93: dict(
        grp="JUMP", conf="medium",
        short="Mario in the air during a jump, strongest high up near the ?-block / brick rows",
        ctx="In HIGH rows: 4.2-4.9 when the last A onset was <=9 decisions ago vs 0.0 at >=16 (jump-age proxy). 58% of its active rows are in "
            "episode 24, almost all in the x812 hop loop where it idles around 2 (loop mean 1.9; 24% of its mass). Scroll split: 4.5 scrolling vs 0.9 running without scroll.",
        look="The on-drivers are the upper middle of the screen (where Mario's head and the high ?-block are during a jump); off-drivers lower right.",
        mont="Top rows: e5 x322 34.2, e28 x323 33.4, e2 x1686 31.5, e13 x344, e9 x297, e2 x346, e17 x298, e15 x377: Mario airborne under or "
             "beside the ?-blocks (v 5-12). HIGH rows where it is off: Mario on the ground (e2 x262, e23 x65).",
        out="At its top activations (~30) it adds about +5.8 to R+A+B over the mean, i.e. it supports holding R+A+B while airborne near blocks."),
    313: dict(
        grp="HIGH-run", conf="high (regime) / low (object)",
        short="running state: Mario at the scroll point moving right over open ground (speed/value unit)",
        ctx="corr(h,Qmax) 0.95, corr(h,speed) 0.70. Speed profile 4.5/3.3/10.1/14.5/27.0 (left, still, slow, medium, fast). Pipe distance: 1.9 at "
            "a pipe base -> 27-29 with no pipe within 120 px. Scroll split: 24.4 scrolling, 17.2 running without scroll, 3.5 standing.",
        look='On-drivers = bottom centre: Mario at the scroll point and the ground ahead of him; when active the largest terms are the bottom-row ground cells (scrolling ground texture).',
        mont="Top rows: e22 x312 49.3, e17 x1243, e10 x314, e9 x1238, e2 x1244 (jumping under the ?-blocks or bricks at full speed). Weak: next "
             "to pipes 1-3 (e2 x488 8.5, e18 x725 8.1, e24 x722 4.8). HIGH-off: approaching pipe 1 (x428-436).",
        out="Mostly a value term; anti L+A+B -0.123 (-2.6)."),
    480: dict(
        grp="HIGH-run", conf="high (regime) / low (object)",
        short="running-state unit, near-duplicate of 313/179 (r 0.98-1.0 with 79, 179, 234, 389, 313)",
        ctx="Speed profile 0.6/2.0/7.3/13.2/25.4; scroll split 23.3 vs 12.4 (running without scroll) vs 2.1 standing. "
            "Peaks x300-400 (~35) and x1500 (42.8); pipe zones x500-750 and x850 low (0.4-7.3).",
        look='Same pattern as 313: the bottom centre switches it on, bottom-row ground cells dominate when active.',
        mont="Top rows: e9 x375 45.6, e26 x363, e9 x1238, e2 x1244, e19 x361 (under ?-blocks/bricks). Weak: e24 x720 1.3, e26 x594 9.2, "
             "e9 x670 10.0 (pipes), e16 x38 16.9 (start).",
        out="Almost a pure value unit: centered column within +-0.054."),
    179: dict(
        grp="HIGH-run", conf="high (regime) / low (object)",
        short="running-state unit, near-duplicate of 480/313",
        ctx="Speed profile 0.7/2.1/7.5/12.7/24.2; scroll split 22.2 vs 12.2 vs 2.2. Highest at x300-350 (36-40) and x1200-1600 (25-44).",
        look='As 313; within active rows the strength is modulated by (3,3) +1.5 (blocks above the centre).',
        mont="Top rows: e2 x346 51.5, e13 x344 51.5, e19 x349, e2 x1244, e2 x1511, e17 x1243 (jumping into ?-blocks/bricks). Weak: e10 x549 1.0, "
             "e17 x706 0.5 (pipes), e24 x884 5.1.",
        out="Almost a pure value unit: centered column within +-0.04."),
    427: dict(
        grp="HIGH-run", conf="medium",
        short="running-state unit, extra-selective for the ?-block / brick zones",
        ctx="x300 bin 34.8 and x1200 36.3 vs 9-17 at x0-200 and x900-1150; scroll split 14.7 vs 6.6 vs 1.4. "
            "Off in only 13 HIGH rows (x400-1110).",
        look='As 313; strength modulated (top vs bottom quartile) by (2,3) +1.9, (3,3) +1.6 = blocks / Mario at mid height above the centre.',
        mont="Top rows: e13 x344 46.3, e2 x346, e17 x1243, e2 x1244, e9 x1226, e19 x349: Mario jumping into the ?-blocks/bricks. Weak: "
             "e17 x803 0.4, e23 x437 4.6, e6 x594 8.2, e10 x116 5.5.",
        out="+1.5 on Q[R+A+B]-Q[R+B] in HIGH rows."),
    166: dict(
        grp="HIGH-run", conf="high (regime) / low (object)",
        short="generic running-state unit (r 0.98-0.99 with 248, 310, 234)",
        ctx="Speed profile 0.7/1.9/7.0/10.3/19.2; scroll split 17.6 vs 10.6 vs 2.0; peaks x1500 (41.6), x300-350 (30-32). "
            "HIGH-off rows: running fast toward pipe 2 (x514-557).",
        look='As 313 (bottom centre switches it on; bottom-row ground dominates when active).',
        mont="Top rows: e2 x1511 45.4, e13 x344, e26 x363, e2 x346, e9 x375 (?-blocks/bricks). Weak: e12 x434 6.4, e10 x592 4.3, e2 x671 3.1 (pipes).",
        out="Favours the right-run actions over the left ones."),
    132: dict(
        grp="HIGH-run", conf="medium",
        short="running-state unit, strongest on the empty ground at the level start (x100-200) and after pipe 4",
        ctx="x100-200 bins 30.7-31.4, x900 26.5, but 7.4-10.2 under the bricks at x1400-1450. Scroll split 19.2 vs 10.7 vs 1.7.",
        look='As 313; the bottom-row ground cells carry most of its activation (largest S: (6,0) +3.3, (6,6) +3.2, (6,1) +2.5).',
        mont="All 12 top rows are x106-185 (e4 x176 39.7, e26 x125, e17 x142, e11 x180): Mario running/jumping over empty ground. Weak: "
             "e21 x876 1.8, e2 x565 2.7, e11 x306 3.3, e4 x435 8.5 (pipes, first Goomba).",
        out="Pushes A: R+A+B minus R+B +0.192 (+3.8 at mean act) and R+A minus R +0.139 (+2.8); the largest pro-A contributor in HIGH rows here "
            "(+4.0 on Q[R+A+B]-Q[R+B] on average)."),
    305: dict(
        grp="HIGH-run", conf="medium",
        short="running-state unit, strongest just after clearing a tall pipe (coming down past pipe 3/4)",
        ctx="x750 25.1, x900-950 22-25, but 3.2-4.3 at x1150-1200 and 2.9 at x1400 (brick rows). In the first-Goomba zone 4.5 in the death "
            "episodes vs 10.6 in the others.",
        look='As 313; its off-drivers are the top row (0,4)-(0,6) (high bricks / blocks), matching its weakness under the brick rows.',
        mont="Top rows: e17 x968 36.6, e5 x791, e9 x792, e2 x790, e12 x791, e2 x954, e12 x944, e20 x781 = Mario landing past pipe 3 or 4. Weak: "
             "e18 x723 2.9, e2 x685 3.3, e15 x722 4.8 (pipe bases). HIGH-off: under bricks (e12 x1219, e17 x1408), pipes 1-2.",
        out="Pro-A: +2.3 on Q[R+A+B]-Q[R+B] in HIGH rows."),
    230: dict(
        grp="HIGH-run", conf="medium",
        short="running with clear ground ahead; suppressed whenever a pipe is ahead; peak = coming down past pipe 3 toward the Goomba pair",
        ctx="Pipe distance (non-stuck): 0.9, 1.8, 2.5, 7.5, 15.4, 15.3 for 0-4, 5-24, 25-59, 60-119, 120-299, >300 px. "
            "x: 22.4-22.7 at x100-200, 7.7 at x250, 0.4-0.8 at x500-600, 26.9 at x750, 20-24 at x900-950.",
        look='As 313; off-drivers (0,4) = high blocks and (4,3) = the height of a tall pipe top in front of Mario.',
        mont="Top rows: e9 x792 35.7, e2 x790, e5 x791, e17 x968, e12 x791, e21 x791 = Mario in the air just past pipe 3 (or 4) with Goombas "
             "ahead. Weak: e24 x722 7.8, e12 x588 7.1, e6 x594 3.3 (pipe bases), e10 x278 8.4. HIGH-off: in the air toward pipe 2 (x533-549).",
        out="Anti-jump: R+A+B -0.233 and R+A -0.200; -3.3 on Q[R+A+B]-Q[R+B] and -3.4 on Q[R+A]-Q[R] in HIGH rows (with 339 the largest anti-A units here)."),
    339: dict(
        grp="HIGH-run", conf="medium",
        short="running/jumping in open or brick areas; silent anywhere in the pipe 2-4 zone (x500-1000)",
        ctx="x300-400 25, x1200-1600 21-32, but <=5 everywhere in x500-1000 even while running (x750: 0.2 where 230/305 peak). "
            "HIGH-off rows (360) are 97% at x400-1000.",
        look='As 313 but centred one cell left ((5,3) strongest); strength modulated by (3,3) +1.9, (2,3) +1.6, (2,2) +1.6 (blocks / Mario above the centre).',
        mont="Top rows: e2 x346 43.9, e13 x344, e9 x1238, e2 x1244, e17 x1243, e22 x368, e2 x1511, e17 x1370: Mario jumping into the "
             "?-blocks/bricks. Weak: e3 x140 6.0, e27 x174/x274, e12 x588 2.0. HIGH-off: e26 x747/x966, e12 x609, e9 x643 (pipes on screen).",
        out="'Run, release A': R+B +0.161 / R+A+B -0.115 / R+A -0.112 (-3.3 on Q[R+A+B]-Q[R+B] in HIGH rows); also a NEGATIVE value term (-0.364)."),
    20: dict(
        grp="HIGH-run", conf="medium",
        short="running with the screen scrolling, mainly during/after jumps",
        ctx="Scroll split 11.1 scrolling vs 2.9 running without scroll (0.0 at x<50, before scrolling starts). HIGH rows: 11.5-14.0 when the "
            "last A onset is <=15 decisions old vs 5.8 later.",
        look='As 313; off-drivers (4,5), (4,3) are at the height of tall pipe tops.',
        mont="Top rows: e2 x954 29.1, e17 x951, e26 x363, e25 x339, e10 x302, e5 x780 (airborne after pipe 3/4 or near the ?-blocks). Weak: "
             "e24 x723 0.4, e4 x435 4.8, e17 x878 3.1 (pipe bases), e28 x86 0.4.",
        out="Prefers R+A over R+A+B: -2.9 on Q[R+A+B]-Q[R+B] but +1.8 on Q[R+A]-Q[R] in HIGH rows."),
    37: dict(
        grp="HIGH-run", conf="low-medium",
        short="weak running unit (not scroll-dependent): highest over pits and at the level start; silent at the first Goomba and at pipes",
        ctx="x0-100 9-12, x250-400 1.0-2.7, x600-900 0-3, x1050 8.3, x1350 16.2. Scroll split 4.1 scrolling vs 5.6 running without scroll. "
            "First-Goomba zone: 0.8 in the death episodes vs 2.7 in the others.",
        look="(6,3) = ground just ahead of Mario; off-drivers (5,2)/(5,3) = objects just above the ground at Mario's column.",
        mont="Top rows: e17 x1370 22.8, e2 x1383 20.5 (over the second pit), e9 x1084 17.8, e12 x1068 17.0 (before the first pit), e19 x66, "
             "e9 x452. Weak: e18 x724 1.4, e21 x551 2.2, e21 x323 1.5.",
        out="Strongest anti-R+A+B unit of this set: -0.613 per unit (-4.5 at mean act); -2.3 on Q[R+A+B]-Q[R+B] in HIGH rows."),
    189: dict(
        grp="JUMP", conf="medium",
        short="Mario high in the air near the upper bricks / ?-blocks (mid-jump, head at block height)",
        ctx="Jump-age proxy: 3.6-4.3 at <=5 decisions after the A onset vs 0.26 at >=16. x1250-1300 24-25 (upper brick row), x300 9.9. "
            "Co-active with 153 (r 0.66) and 93 (0.65). Scroll split 4.6 vs 1.0.",
        look='Besides (5,4)/(6,4), the upper right (0,6), (1,6), (1,4) (+1.4 each) = the upper brick row / Mario high up.',
        mont="Top rows: e17 x1311 32.1, e2 x1289 30.3, e5 x322 30.2, e28 x323, e6 x310, e17 x1266: Mario's head at the brick / ?-block row. "
             "Weak: e24 x845 0.4, e28 x429 1.1, e2 x107 1.2.",
        out="Against right-jumps while high in the air: R+A -0.190, R+A+B -0.168; for L+A+B / L+A (+0.16)."),
    153: dict(
        grp="JUMP", conf="medium",
        short="take-off of a jump (first ~5 decisions after the A onset), mostly 25-50 px in front of tall pipes 3/4",
        ctx="Jump-age proxy: 4.7 (1-2), 3.8 (3-5), <=1.1 later. x650 8.2, x1000 13.6, x250 12.7 (jump at the first Goomba).",
        look='(5,4) dominates (+7.6), then (5,2), (6,3), (4,3) +2.2: Mario lifting off just above the ground near the centre.',
        mont="Top rows: e9 x855 28.5, e12 x848, e9 x699, e22 x694, e5 x847, e2 x851, e2 x685, e5 x698: Mario just leaving the ground before "
             "pipe 3 or 4 (age 1-3). Weak: start of level (e26 x3, e6 x36, e20 x23 ~1).",
        out="Keeps A without B during the take-off: R+A minus R +0.211, R+A minus R+B +0.345; large value term (+0.444)."),
    228: dict(
        grp="JUMP", conf="medium",
        short="Mario rising toward overhead blocks (?-block structure at the first Goomba, brick rows)",
        ctx="x250-350 13-21, x1200-1550 11-27, ~0 elsewhere. First-Goomba zone: active in 98% of the last 6 rows of the 7 death episodes "
            "(mean 12.7) and 83% of survivor rows (15.2).",
        look='Plus the upper band (0,4) +2.4, (0,5) +2.2 (high ?-block / bricks).',
        mont="Top rows: e21 x299 33.5, e18 x291, e25 x303, e22 x291, e17 x1347, e28 x299, e10 x302, e2 x1301: Mario 2-5 decisions into a jump "
             "just below the ?-blocks/bricks. Weak: e19 x454 3.2, e26 x17 2.1, e22 x173 1.5.",
        out="Small action effect (R+A +0.102, R+A+B -0.087) but a large NEGATIVE value term (-0.402 -> -4.1 on every Q)."),
    397: dict(
        grp="RARE", conf="low-medium",
        short="screen centre empty: level start with Mario left of the scroll point (slow), or Mario falling into a pit",
        ctx="Never active in the loops. About 55% of its activation mass is at x0-50 (mean 5.8); top 2 rows are pit deaths (Q -9 / -7). "
            "Speed: ~1 when slow vs 0.1 at >8 px/decision. Pre-activation when off averages -110.",
        look='Inhibited by the centre: the huge on-driver values are cells whose (mostly negatively weighted) features are ABSENT when it fires; its positive terms are top-left (0,1) +2.2, (0,2) +1.8.',
        mont="Top rows: e26 x1122 32.1, e17 x1410 29.5 (Mario dropping into the pits), e6 x399 13.4, e10 x106 12.4, e21 x521, e2 x18, "
             "e21 x21. Weak: e16 x67, e25 x46, e22 x47 (level start).",
        out="Anti R+A+B (-0.353) with a negative value term (-0.600)."),
    421: dict(
        grp="RARE", conf="low-medium",
        short="Mario very high on screen (on/above the upper brick row); rare",
        ctx="x1400 bin 16.2, x1200 9.7; co-active with 298 (r 0.59) and 397 (0.48). Slight activity at the level start (x<50 2.3).",
        look="The on-drivers are Mario's usual ground spot being empty, plus the upper right (0,4) +2.4, (1,6) +1.9; when active the largest positive terms are (1,4)-(1,6) ~+1.3.",
        mont="Top rows: e17 x1410 32.6 (Q -3, before the pit), e12 x1222 29.1, e2 x1686 27.0, e9 x1202, e17 x1195, e2 x1204, e2 x1404: "
             "Mario up at the upper brick row. Weak: e6 x40, e21 x4, e9 x29 (start), e21 x514.",
        out="Against right-jumps (R+A+B -0.269, R+A -0.232), for L+A / L+A+B; negative value term (-0.538)."),
    139: dict(
        grp="RARE", conf="low",
        short="closing in on the first Goomba (x240-306) during a jump; much more in the episodes that die there",
        ctx="First-Goomba zone (x230-320): mean 4.1 in the 7 death episodes (active in 83% of their last 6 rows, 7.2-14.9 in the final row of "
            "5 of 7) vs 1.1 in the other episodes (33%). Also x1014-1021 (~8).",
        look="Upper right (plus (3,6) +2.7); its off-drivers are Mario's usual ground spot.",
        mont="Top rows: e0 x301 14.9 (Q 13, dies), e11 x258 14.0, e16 x247 13.7, e16 x306 11.7 (Q 10, dies), e11 x306 11.1 (Q 8, dies), "
             "e15 x244, e23 x243. Weak: e19 x241 0.7, e15 x292 0.9, e24 x826 0.7.",
        out="Against right-jumps (R+A -0.179, R+A+B -0.123), for L+A+B / up; at 15 it moves R+A by -2.7: too small to matter now."),
}

NAMES_SHORT = {"noop": "noop", "R": "R", "R+A": "R+A", "R+B": "R+B", "R+A+B": "R+A+B", "A": "A", "L": "L", "L+A": "L+A",
               "L+B": "L+B", "L+A+B": "L+A+B", "down": "down", "up": "up"}


def spark(u):
    bins = {b["x0"]: b["mean"] for b in s1[str(u)]["xbins"]}
    mx = max(v for k, v in bins.items())
    chars = ""
    for x0 in range(0, 1800, 50):
        v = bins.get(x0)
        if v is None:
            chars += " "
            continue
        f = v / mx if mx > 0 else 0
        chars += " " if f < 0.03 else "." if f < 0.15 else ":" if f < 0.3 else "-" if f < 0.45 else "=" if f < 0.6 else "+" if f < 0.75 else "*" if f < 0.9 else "#"
    return chars, mx


def cells(lst, signed=True):
    out = []
    for c in lst:
        if len(c) == 4:
            out.append(f"({c[0]},{c[1]}) m{c[2]:.1f} {c[3]:+.1f}")
        else:
            out.append(f"({c[0]},{c[1]}) {c[2]:+.1f}")
    return ", ".join(out)


def xpeaks(u):
    bins = [b for b in s1[str(u)]["xbins"] if b["n"] >= 5]
    top = sorted(bins, key=lambda b: -b["mean"])[:4]
    return ", ".join(f"x{b['x0']}: {b['mean']:.1f}" for b in top)


L = []
L.append("# Unit atlas B: 22 hidden units of Linear 7 (baseline trace, call 000)")
L.append("")
L.append("Analyst unit-atlas-B. Recorded data only (trace.npz, cached conv features, base.npz); no game play, no fitting. "
         "Scripts: `analyze.py` (rates, x bins, spatial maps, montages), `analyze2.py` (jump age, pipe distance, speed, "
         "modulation, zoom montages), `scroll_split.py`, `situations.py`, `goomba_check.py`, `build_atlas.py` (this file). "
         "Raw numbers: `stats.txt`, `stats2.txt`, `xbins.txt`, `xmatrix.txt`, `situations.txt`, `montage_legend.txt`.")
L.append("")
L.append("**Definitions.** LOW = Qmax <= 5 (10526 rows), HIGH = Qmax > 50 (2056 rows), MID = rest (561). *Stuck* = rows of the 5 "
         "time-limit episodes after they first came within 10 px of their final max x (9450 rows; the retreat loops at x~611 "
         "(eps 3, 4, 15, 28) and x~812 (ep 24)). *Speed* v = (x(i)-x(i-3))/3 px per decision. *Jump age* = decisions since the "
         "last A onset (A pressed after a decision without A) - a proxy for being airborne, not a measurement. *Pipe distance* = "
         "blocking x of the next pipe ahead (434, 594, 722, 898) minus x. *Scroll split*: the screen scrolls when the ground rows "
         "74-83 change (starts at x~76-93).")
L.append("")
L.append("**Where it looks.** Feature grid cell (r,c) has a 36x36-px receptive field centred at picture pixel (8r+18, 8c+18). "
         "Row 6 = ground band (picture rows 48-84, ground surface at ~72), rows 5-6 cols 2-3 = Mario's usual spot while scrolling "
         "(picture col 33-40); the ?-block row (4 blocks up) is around cell row 3-4, the high ?-block / upper brick row around row 0-1; "
         "pipe 3/4 tops at cell row 4-5. *mass cells* = top cells of sum_ch |w|*mean feature over the unit's active rows, with the "
         "signed sum w*feature after it. *on-drivers* = cells with the largest sum_ch w*(mean f | active - mean f | inactive), "
         "i.e. what switches the unit on.")
L.append("")
L.append("**Output.** Centered W9 column = W9[:,u] - mean over actions (only differences matter); in brackets: column value times the "
         "mean activation when active. *Value* = column mean (shifts every Q equally). Images: `img/u<N>.png` (12 top rows "
         "green, 6 weak rows blue, prototype row: mean of top 60 rows, ON-OFF picture, S map, D map, motion) and `img/u<N>_zoom.png` "
         "(8 top, 4 weak, up to 4 red-header rows of the unit's main regime where it is OFF; 3x, rows 20-84); `img/u<N>_mod.png` = mean "
         "picture of the top vs bottom quartile of its active rows and the cell map of what separates them. Tile headers: E episode, "
         "P position in episode, X x, H activation, Q Qmax, action (* = random), AGE jump age, V speed. Boxes: red / orange / "
         "yellow = 1st-3rd largest positive per-row contribution cell, cyan = most negative.")
L.append("")
L.append("## Summary table")
L.append("")
L.append("| unit | group | fires all / LOW / HIGH | act mean (max) | stuck mass | detects (short) | conf | favours | disfavours | value |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for u in UNITS:
    a = s1[str(u)]
    d = D[u]
    fav = "; ".join(f"{n} {c:+.3f} ({v:+.1f})" for n, c, v in a["favours"])
    dis = "; ".join(f"{n} {c:+.3f} ({v:+.1f})" for n, c, v in a["disfavours"])
    L.append(f"| {u} | {d['grp']} | {a['rate_all']:.0%} / {a['rate_low']:.0%} / {a['rate_high']:.0%} | {a['mean_act']:.1f} ({a['max_act']:.1f}) "
             f"| {a['mass_stuck']:.0%} | {d['short']} | {d['conf']} | {fav} | {dis} | {a['W9_mean']:+.3f} ({a['value_shift']:+.1f}) |")
L.append("")
L.append("Groups: TONIC = always on; LOW = on in the stuck / pipe-blocked regime; HIGH-run = on while running right (Mario at the "
         "scroll point, screen scrolling; r 0.74-0.95 with Qmax); JUMP = on during jumps (by the jump-age proxy and the montages); "
         "RARE = < 3% of rows. All HIGH-run units are <= 1.3 at pipe bases and <= 0.04 in both stuck loops.")
L.append("")
# key points (numbers from situations.json + recorded Q + 9.bias)
import sys as _sys  # noqa: E402
import numpy as _np  # noqa: E402
_sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from common import ROOT as _ROOT, load_trace as _lt  # noqa: E402
_t, _ = _lt(0)
_q = _t["q"]
_low = _q.max(1) <= 5
_high = _q.max(1) > 50
_b9 = _np.load(_ROOT / "base.npz")["9.bias"]
_rec_lab = float((_q[_low, 9] - _q[_low, 4]).mean())
_rec_rab = float((_q[_high, 4] - _q[_high, 3]).mean())
C = sit["contrib"]
L.append("## Key points")
L.append(f"- LOW regime (stuck / pipe-blocked): 463, 322, 379 are on in ~100% of LOW rows and nearly silent while running (HIGH "
         f"rates 15%, 7%, 6%). Averaged over LOW rows "
         f"their contributions to Q[L+A+B]-Q[R+A+B] conflict: 322 {C['322'][2]:+.1f}, 379 {C['379'][2]:+.1f} vs 463 {C['463'][2]:+.1f}; "
         f"the tonic 446 adds {C['446'][2]:+.1f}. Sum over all 512 units {sit['contrib_all'][2]:+.1f}, 9.bias {_b9[9] - _b9[4]:+.2f}, "
         f"recorded mean Q[L+A+B]-Q[R+A+B] in LOW rows {_rec_lab:+.2f}.")
L.append(f"- HIGH regime (running): the 11 HIGH-run units add a positive value term (column means +0.11..+0.26, but 339 -0.36; "
         f"together about +28 on every Q at their mean activations) and split on A vs no-A. Mean contribution to Q[R+A+B]-Q[R+B] over HIGH rows: pro-A 132 {C['132'][0]:+.1f}, 446 {C['446'][0]:+.1f}, "
         f"305 {C['305'][0]:+.1f}, 427 {C['427'][0]:+.1f}; anti-A 230 {C['230'][0]:+.1f}, 339 {C['339'][0]:+.1f}, 20 {C['20'][0]:+.1f}, "
         f"37 {C['37'][0]:+.1f} (all 512 units {sit['contrib_all'][0]:+.1f}, 9.bias {_b9[4] - _b9[3]:+.2f}, recorded {_rec_rab:+.2f}).")
L.append("- Jump-phase units 93, 189, 153, 228 fire mostly within ~5-9 decisions of an A onset (153 at take-off, 228 rising under "
         "blocks, 189/93 high up near blocks); all four are active in the first-Goomba zone (x 230-320, means 4.4-14.4). 139 (rare, small) fires more in "
         "the 7 first-Goomba death episodes (4.1) than in survivors at the same x (1.1) and pushes against R+A / R+A+B.")
L.append("- The two retreat loops are not identical for these units: 446 is 50.2 at x611 vs 57.1 at x812, 463 8.0 vs 10.6, 379 9.6 vs "
         "11.2, 93 0.0 vs 1.9 (ep 24 only).")
L.append("")
L.append("## x profiles (mean activation per 50-px bin, all rows, scaled to each unit's max bin)")
L.append("")
L.append("```")
L.append("scale: ' '<3%  .<15%  :<30%  -<45%  =<60%  +<75%  *<90%  #>=90% of the unit's max bin mean")
lab = [" "] * 60
for k, t_ in zip(range(0, 40, 5), ["0", "250", "500", "750", "1000", "1250", "1500", "1750"]):
    for j, ch in enumerate(t_):
        lab[12 + k + j] = ch
L.append(("x:" + "".join(lab)[2:]).rstrip())
L.append((" " * 12 + "|    " * 8).rstrip())
for u in UNITS:
    c, mx = spark(u)
    L.append(f"u{u:<4d} {mx:5.1f} {c}")
L.append("```")
L.append("Bins x600 and x800 are dominated by the stuck loops (7614 of 7821 and 1745 of 1899 rows); non-stuck means per bin are in "
         "`xmatrix.txt`. Pipes block at x 434 / 594 / 722 / 898; the first Goomba kills at x 305-313; pits near x 1104 and 1360.")
L.append("")
L.append("## Activity by situation, and contribution to the key action differences")
L.append("")
n = sit["n"]
L.append("| unit | " + " | ".join(f"{k} (n={n[k]})" for k in sit["situations"]) + " | RAB-RB in HIGH | RA-R in HIGH | LAB-RAB in LOW |")
L.append("|" + "---|" * (1 + len(sit["situations"]) + 3))
for u in UNITS:
    m = sit["mean"][str(u)]
    c = sit["contrib"][str(u)]
    L.append(f"| {u} | " + " | ".join(f"{v:.1f}" for v in m) + f" | {c[0]:+.2f} | {c[1]:+.2f} | {c[2]:+.2f} |")
ca = sit["contrib_all"]
L.append(f"| all 512 | " + " | ".join("" for _ in sit["situations"]) + f" | {ca[0]:+.2f} | {ca[1]:+.2f} | {ca[2]:+.2f} |")
L.append("")
L.append("Situations: START x<76 = before the screen scrolls; RUN open = HIGH, jump age >= 10, next pipe >= 120 px ahead; JUMP = HIGH "
         "and jump age <= 5; GOOMBA = non-stuck x 230-320 (all eps / the 7 eps that died there); PIPE BASE = non-stuck, within 5 px "
         "of a pipe's blocking x, v < 2; LOOP = stuck rows. Last 3 columns: mean over the given rows of h_u * (W9[a,u] - W9[b,u]), "
         "e.g. RAB-RB = contribution to Q[R+A+B]-Q[R+B] (positive = favours holding A); row 'all 512' = sum over all hidden units "
         "(without 9.bias).")
L.append("")
L.append("## Units")
for u in UNITS:
    a, b, d = s1[str(u)], s2[str(u)], D[u]
    L.append("")
    L.append(f"### {u} - {d['short']} (confidence: {d['conf']})")
    p = b["pct_active"]
    L.append(f"- **Firing:** all {a['rate_all']:.1%} | LOW {a['rate_low']:.1%} | MID {a['rate_mid']:.1%} | HIGH {a['rate_high']:.1%}; "
             f"when active mean {a['mean_act']:.2f} (p10/p50/p90 {p[0]:.1f}/{p[1]:.1f}/{p[2]:.1f}), max {a['max_act']:.1f}; "
             f"activation mass LOW {a['mass_low']:.0%} / HIGH {a['mass_high']:.0%} / stuck loops {a['mass_stuck']:.0%}; "
             f"mean when active in LOW {a['mean_act_low']:.1f}, in HIGH {a['mean_act_high']:.1f}.")
    lp = sit["mean"][str(u)]
    L.append(f"- **x bins:** peaks {xpeaks(u)}; loops x611 {lp[6]:.1f}, x812 {lp[7]:.1f}. {d['ctx']}")
    if a["rate_all"] >= 0.9999:
        drv = "on/off drivers undefined (never off)"
    else:
        drv = f"on-drivers {cells(a['top_D_cells'][:3])}; off-drivers {cells(a['bot_D_cells'][:2])}"
    L.append(f"- **Where it looks:** mass cells {cells(a['top_mass_cells'][:3])}; {drv}. {d['look']}")
    L.append(f"- **Montage** (`img/u{u}.png`, `img/u{u}_zoom.png`): {d['mont']}")
    fav = ", ".join(f"{nm} {c:+.3f} ({v:+.1f})" for nm, c, v in a["favours"])
    dis = ", ".join(f"{nm} {c:+.3f} ({v:+.1f})" for nm, c, v in a["disfavours"])
    L.append(f"- **Output:** favours {fav}; disfavours {dis}; value {a['W9_mean']:+.3f} ({a['value_shift']:+.1f} on every Q at mean act). "
             f"R+A+B-R+B {a['RAB_minus_RB']:+.3f}, R+A-R {a['RA_minus_R']:+.3f}, L+A+B-R+A+B {a['LAB_minus_RAB']:+.3f} per unit of activation. {d['out']}")
L.append("")
L.append("## Caveats")
L.append("- Descriptions come from montages (pictures are 84x84 grayscale, Mario ~5x6 px) plus summary statistics; 'airborne' relies on "
         "the jump-age proxy and visual inspection, not on a measured Mario y. Statements about specific objects (pits, Goombas, blocks) "
         "are medium/low confidence; regime statements (LOW vs HIGH, speed, scrolling) are well supported.")
L.append("- The HIGH-run units are highly redundant over all rows (pairwise r 0.86-0.99 for 313/480/179/427/166/132) because they "
         "all switch with the regime; their top rows are the same few moments (jumping under the ?-blocks at x 330-375 and the "
         "bricks at x 1222-1244, Qmax 100-117), so 'top row' differences between them are weak evidence. Within HIGH rows they "
         "split: 313/480/179 r 0.88-0.95; a 'blocks overhead' pair 427/339 (r 0.78 with each other, 0.75-0.89 with 179); an "
         "'open ground / past a pipe' group 132/305/230 (r 0.63-0.73); 37 is unrelated to all of them (r -0.16..0.24). "
         "See `corr_high.py`.")
L.append("- 'Weak rows' of LOW units are mostly the stuck loops; of HIGH units mostly rows near pipes. All numbers are from 30 games of one "
         "baseline call; the x>1000 bins have few rows (3-30).")
(HERE / "ATLAS.md").write_text("\n".join(L), encoding="utf-8")
print("lines:", len(L))
