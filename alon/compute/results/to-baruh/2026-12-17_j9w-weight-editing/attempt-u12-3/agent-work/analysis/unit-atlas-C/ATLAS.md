# Unit atlas C: 22 hidden units of Linear 7 (baseline call 000)

Analyst: unit-atlas-C. Data: `log/calls/000/trace.npz` (13143 rows), conv features `work/cache/feat_000.npz` (13053 rows), `base.npz`. No game play, no fitting, no weight edits. All numbers come from `stats.json` / `extra.json` (scripts in this folder).

**Definitions.** LOW = Qmax <= 5 (10526 rows), HIGH = Qmax > 50 (2056), MID = the rest (561). *Stuck rows* = rows of the 5 time-out episodes (3, 4, 15, 24, 28) after their last gain in max x (9383 rows; Mario's estimated screen column is < 14 in 99% of them, i.e. the retreat-to-the-left-edge loop). *Scroll column*: estimated Mario picture column = (x - max(0, running max x - 112)) * 84/256 (checked on pictures to about 2 px); while scrolling it is ~37. *Mass cells*: W7[u] reshaped to (64,7,7); per cell sum_c |w| * mean feature over the rows where u is active (bracket = signed sum_c w * mean feature, i.e. the cell's mean contribution to the pre-activation). *Drive cells*: sum_c w * (mean feature when active - mean feature when inactive), i.e. what turns it on. Cell (r,c) sees picture rows 8r..8r+35 and cols 8c..8c+35 (centre 8r+17.5, 8c+17.5); Mario's scroll column ~37 lies in cells c=2-4, the ground top (row ~72) in r=5-6.

**Probes** (forward passes of the frozen conv stack on the recorded inputs of each unit's 12 top rows): *occlusion* = a 7x7-pixel patch (12x12 grid) set to sky grey 137 in all 4 pictures; 'best patch' = the one that lowers the pre-activation most, given as picture (row, col) of its centre and the fraction removed (caveat: grey on the ground looks like a gap). *Motion*: static = 4 copies of the newest picture, reversed = pictures in reverse time order; reported as pre-activation ratio to the real input. *Output*: centered W9 column (W9[:,u] - mean over actions); 'x act' = column x mean activation when active. *Flips*: share of the unit's active, non-random rows where removing h_u * W9[:,u] from Q changes the argmax (a statistic on recorded Q, not an edit); in LOW rows the top-2 Q gap is only ~0.05, so small columns flip many decisions there.

Images (all looked at): `img/u<unit>.png` = 12 top rows (rows 1-2), 6 weak rows (row 3), summary (row 4: mean of top-50 pictures, mean occlusion drop, drive map, mass map, x profile with stuck share in red, centered W9 column). Red box = best occlusion patch, orange = second, blue = patch whose occlusion raises the unit; yellow tick = estimated Mario column; label s = static/real ratio. `img/z<unit>_top.png` = zoomed crops with per-patch occlusion heat (red lowers, blue raises). `img/seq_e17_20_35.png` = the ep 17 first-Goomba pass. Full x-bin table: `xbins.tsv`; raw numbers: `stats.txt`, `extra.txt`.

## Summary table

f = firing rate in % (all / LOW / HIGH); act = mean when active / max; favours / disfavours = centered W9 value (value x mean act).

| unit | regime | f all/LOW/HIGH % | act mean/max | detects (short) | conf | favours | disfavours |
|---|---|---|---|---|---|---|---|
| 129 | tonic; LOW 98% (weak), peak HIGH | 88 / 98 / 43 | 3.1 / 24.0 | overhead blocks + tonic stuck-loop activity | medium (peak) / low (tonic part) | L+A+B +0.08 (+0.2), L +0.06 (+0.2) | R+A+B -0.13 (-0.4), R+A -0.09 (-0.3) |
| 335 | LOW (97%) + pipe bases | 85 / 97 / 30 | 3.4 / 23.9 | Mario touching the left side of a pipe | high (pipe contact) | R+A+B +0.16 (+0.5), R+A +0.04 (+0.1) | L+A+B -0.04 (-0.1), L+B -0.04 (-0.1) |
| 349 | LOW / stuck (100% of LOW) | 84 / 100 / 5 | 13.4 / 32.8 | tall pipe in the centre-right of the screen | high | L+A+B +0.24 (+3.3), L+A +0.17 (+2.3) | R+A+B -1.05 (-14.1), R+B -0.18 (-2.4) |
| 367 | LOW / stuck (100% of LOW) | 83 / 100 / 4 | 7.8 / 18.2 | tall pipe in the centre (twin of 349) | high | L+A +0.14 (+1.1), L +0.13 (+1.0) | R+A+B -0.73 (-5.7), R+B -0.13 (-1.0) |
| 471 | HIGH (100% of HIGH) | 23 / 5 / 100 | 22.3 / 48.4 | running at the scroll column (generic) | high (regime) / medium (exact feature) | R+A+B +0.09 (+2.0), R+A +0.04 (+0.8) | L+A -0.05 (-1.1), L+A+B -0.04 (-0.8) |
| 343 | HIGH (90%) | 22 / 8 / 90 | 9.6 / 39.0 | airborne + scrolling, peak just past the first Goomba | medium | R+A+B +0.13 (+1.2), A +0.03 (+0.2) | R -0.07 (-0.6), L+A+B -0.05 (-0.5) |
| 79 | HIGH (100%) | 18 / 0 / 100 | 22.0 / 44.3 | running cluster (scroll column + motion) | high (regime) / low (what separates it from its twins) | L+A +0.10 (+2.2), R+A +0.02 (+0.5) | R+B -0.10 (-2.2), R -0.03 (-0.8) |
| 170 | HIGH (100%) | 18 / 0 / 100 | 21.5 / 47.0 | running cluster (scroll column + motion) | high (regime) / low (distinction) | L +0.06 (+1.2), L+A +0.05 (+1.1) | R+A -0.10 (-2.2), up -0.03 (-0.6) |
| 389 | HIGH (100%) | 18 / 0 / 100 | 20.2 / 47.5 | running cluster (scroll column + motion) | high (regime) / low (distinction) | R+A +0.04 (+0.7), noop +0.04 (+0.7) | L+A+B -0.09 (-1.8), L+B -0.03 (-0.6) |
| 92 | HIGH (99%) | 17 / 0 / 99 | 21.5 / 46.2 | running cluster (scroll column + motion) | high (regime) / low (distinction) | L+A+B +0.06 (+1.3), L+B +0.04 (+0.9) | down -0.05 (-1.1), L+A -0.04 (-0.9) |
| 310 | HIGH (98%) | 17 / 0 / 98 | 20.1 / 45.5 | running cluster, cloud-cued (scroll column + motion) | high (regime) / low (distinction) | noop +0.05 (+1.0), R+A+B +0.04 (+0.7) | R+A -0.07 (-1.4), R+B -0.02 (-0.4) |
| 411 | HIGH (69%) | 16 / 4 / 69 | 8.0 / 30.8 | airborne beside floating bricks | medium | L+A+B +0.03 (+0.3), L+A +0.03 (+0.2) | R+A+B -0.16 (-1.2), R+B -0.01 (-0.1) |
| 213 | HIGH (77%) | 15 / 3 / 77 | 6.3 / 21.8 | bush on the ground ahead | medium | R+B +0.20 (+1.3), noop +0.05 (+0.3) | L+A -0.10 (-0.6), L+A+B -0.08 (-0.5) |
| 227 | HIGH (82%) | 14 / 0 / 82 | 8.4 / 27.2 | airborne with an enemy just ahead/below | medium | R+A +0.37 (+3.1), up +0.05 (+0.4) | R+A+B -0.28 (-2.3), R+B -0.17 (-1.4) |
| 429 | HIGH (76%) | 13 / 0 / 76 | 21.4 / 62.0 | first-Goomba approach scene (hill cue) | medium | L+A +0.12 (+2.5), R+A +0.11 (+2.4) | R+A+B -0.22 (-4.6), R+B -0.18 (-3.9) |
| 15 | HIGH (68%) | 12 / 0 / 68 | 11.4 / 39.3 | first-Goomba scene (left-bush cue) | medium-low | R+A+B +0.48 (+5.4), R+B +0.13 (+1.4) | L+A+B -0.13 (-1.5), noop -0.10 (-1.1) |
| 89 | HIGH (58%) | 10 / 0 / 58 | 8.5 / 26.5 | high long jump (A held) while scrolling | medium-low | R+B +0.13 (+1.1), up +0.03 (+0.3) | R+A -0.20 (-1.7), L+B -0.04 (-0.3) |
| 370 | MID/HIGH (34% of HIGH) | 7 / 1 / 34 | 4.8 / 15.8 | drop ahead/below: pit edge, pipe top | low-medium | L+A +0.14 (+0.7), L+A+B +0.09 (+0.5) | R+B -0.13 (-0.6), R+A -0.12 (-0.6) |
| 329 | LOW-ish (pipe-2 stalls) | 7 / 4 / 15 | 6.9 / 17.0 | pipe-2 approach place cell (cloud cue) | medium | L+A+B +0.14 (+0.9), L+A +0.12 (+0.8) | R+A+B -0.30 (-2.1), R+B -0.11 (-0.8) |
| 510 | rare (start of level) | 2 / 0 / 11 | 5.9 / 19.0 | start screen / Mario low-left with A released | medium | R+A +0.17 (+1.0), L+A +0.16 (+0.9) | R+B -0.35 (-2.1), R+A+B -0.34 (-2.0) |
| 298 | rare (events) | 2 / 0 / 9 | 7.4 / 40.1 | pit under Mario (+ start screen) | medium (two modes) | R+A +0.31 (+2.3), L+A+B +0.24 (+1.8) | R+B -0.22 (-1.6), R+A+B -0.18 (-1.3) |
| 26 | rare (HIGH) | 1 / 0 / 2 | 6.1 / 34.8 | high ?-block up-right of Mario | medium-high (location) | L+A +0.14 (+0.8), R+A +0.12 (+0.7) | R+A+B -0.56 (-3.4), R+B -0.17 (-1.0) |

## Cross-unit observations

- **Two families.** Pipe/stuck units 349, 367 (on in 100% of LOW rows) plus 335 and the tonic 129, versus the running family 471, 79, 170, 389, 92, 310 (on in 98-100% of HIGH rows, 0-0.4% of LOW). The running units need Mario at the scroll column (non-stuck rows: 79/170/389/92/310 give 16-20 at screen col 36-42 vs 4-6 elsewhere; 471 21.7 vs 8-14) and frame motion (static frames keep 36-79%); in the stuck loop the camera is locked and Mario stands at the left edge, so each of them is active in at most 2 of the 9383 stuck rows.
- **Pipe stall mechanism (this set).** At a tall-pipe foot 349 (R+A+B -1.05 x 26-33 = -27 to -35) and 367 (-0.73 x 15-18 = -11 to -13) overwhelm 335 (+0.16 x 20 = +3); in the retreat loop they still give about -14.7 and -6.0 on R+A+B (349/367 at 14/8) while 129/335 add -0.3/+0.5. 349 and 367 do not care where Mario is (pure layout, no motion), so they stay on as long as the camera shows the pipe.
- **Place cells keyed on scenery.** Several HIGH units are driven by background landmarks rather than by enemies: 429 (small hill behind Mario) and 15 (far-left bush) at the first-Goomba approach x 255-314, 329 (a cloud) at the pipe-2 approach, 343/310/129 (the cloud at the top centre around x 330-350), 510/298 (start screen). Their x profiles are therefore sharp and level-specific.
- **Motion** (median static/real over the 12 top rows). Motion-driven (< 0.4): 343, 310, 213, 227, 429, 89; partially (0.45-0.85): 471, 79, 170, 389, 92, 15, 370, 329, 129. Pure layout (~1 or more): 349, 367, 335, 411, 510, 298, 26 (26 is even twice as strong on static frames).
- **A-held related.** 227 (favours R+A, i.e. keep A) and 89 (favours R+B over R+A, i.e. release A) both grow when A has been held >= 9 decisions (13.9 and 10.8 vs 6.5 and 4.6 without A). 411 is nearly off in that case. 510 is active mostly when A was released.
- **Pits.** 298 ramps up over the 5 decisions before Mario falls into the second pit (ep 17) and favours R+A (+0.31) / disfavours R+B (-0.22) but was outweighed; 370 is on at the first pit edge (ep 26) and favours L+A, disfavours R+B/R+A.
- **Size of effects.** Columns of the running family are small (|col| <= 0.10) but activations are 20-48, so each moves single actions by ~1-2 Q units in HIGH rows (median top-2 gap there 0.8-1.1). Their common (mean over actions) component is large and positive (+0.13 to +0.24 x 20-22 = +2.9 to +5.2 on all Q), i.e. they carry the value level, not the choice.

## Per-unit sections

### Unit 129: overhead blocks + tonic stuck-loop activity (tonic; LOW 98% (weak), peak HIGH; confidence medium (peak) / low (tonic part))
- **Firing**: all 88.0% (n 11563, 30 episodes) | LOW 98.1% | MID 64.5% | HIGH 42.6%. When active: mean 3.09, p90 5.56, max 24.05 (mean in LOW 2.69, in HIGH 6.56). Bias b7 -0.129.
- **Where (mean act per 50-x bin, all rows)**: 300: 12.4 | 1400: 15.7 (n10) | 1450: 10.9 (n5) | 1500: 19.8 (n5) | 1550: 13.6 (n6) | 1650: 10.4 (n8). Activation mass: stuck rows 63%, time-out episodes 67%, LOW 78%, HIGH 16%. corr with Qmax +0.03, with x-speed +0.03, with Mario screen col +0.15.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,0) 3.50 [+2.84], (5,3) 2.34 [-0.00], (4,4) 2.28 [+1.29]; drive + (4,5) +1.31, (4,4) +1.28, (3,3) +1.25; drive - (5,3) -0.99, (6,0) -0.79. Occlusion best patch (median of 12 top rows) at picture row 17, col 42 (Mario col +5), removes 27%. Motion: static/real 0.84, reversed/real 0.47.
- **Detects**: Mario high in the air under/among floating bricks and ?-blocks (x 300-350, 1400-1700); plus a weak near-constant ~2.4 through the stuck loops.
- **Output**: centered W9 favours L+A+B +0.08 (x act +0.25), L +0.06 (x act +0.18); disfavours R+A+B -0.13 (x act -0.41), R+A -0.09 (x act -0.29). R+A+B-R+B -0.09, R+A-R -0.08, L+A+B-R+A+B +0.21; common shift -0.121 x act (-0.38). Flips 66% of its active policy rows (L+A+B instead of R+A 2432, A instead of R+A 2138).
- Top rows: e2 x1574-1686, x 299-344 in 9 episodes (Mario airborne below the ?-block group), one pipe-3 row (e12 x671). Best occlusion patch is in the top band (cloud above the blocks, picture row ~17) in 8/12 rows (20-86%); the rest is spread over blocks and the ground behind Mario.
- ep 17 pass: 0 -> 10-16 while Mario is airborne at x 298-344. Reversed frame order keeps 47%, static frames 84% (mildly motion-sensitive).
- 63% of its activation mass comes from stuck rows only because they are so many: it is on in 99.8% of them, mean 2.39.
- Images: `img/u129.png`, `img/z129_top.png`.

### Unit 335: Mario touching the left side of a pipe (LOW (97%) + pipe bases; confidence high (pipe contact))
- **Firing**: all 85.5% (n 11235, 30 episodes) | LOW 96.5% | MID 80.4% | HIGH 30.4%. When active: mean 3.44, p90 5.97, max 23.92 (mean in LOW 3.11, in HIGH 5.64). Bias b7 +0.168.
- **Where (mean act per 50-x bin, all rows)**: 0: 6.0 | 50: 5.4 | 550: 8.6 | 650: 6.0 | 700: 5.8 | 850: 8.4; outside the time-out episodes: 0: 6.0 | 550: 9.1 | 650: 6.3 | 700: 6.5 | 800: 6.0 | 850: 8.4. Activation mass: stuck rows 61%, time-out episodes 66%, LOW 82%, HIGH 9%. corr with Qmax -0.18, with x-speed -0.24, with Mario screen col +0.09.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (5,2) 3.68 [+2.42], (6,2) 3.67 [-1.73], (6,1) 3.52 [-1.33]; drive + (5,4) +3.04, (5,2) +2.10, (5,3) +2.08; drive - (6,2) -0.61, (0,1) -0.55. Occlusion best patch (median of 12 top rows) at picture row 59, col 45 (Mario col +9), removes 34%. Motion: static/real 0.96, reversed/real 1.01.
- **Detects**: Mario standing against the left side of a pipe (pipe 2 x594, pipe 3 x695-722, pipe 4 x881-894); weak (~3) in the stuck loops with Mario at the far-left edge; also the level start (x 0-100).
- **Output**: centered W9 favours R+A+B +0.16 (x act +0.53), R+A +0.04 (x act +0.14); disfavours L+A+B -0.04 (x act -0.15), L+B -0.04 (x act -0.14). R+A+B-R+B +0.15, R+A-R +0.05, L+A+B-R+A+B -0.20; common shift +0.137 x act (+0.47). Flips 30% of its active policy rows (A instead of L+A+B 1903, up instead of A 420).
- Best occlusion patch: pipe lip (row 52) in 5/12 or Mario at the pipe foot (rows 66-73, cols 31-45) in 6/12, removing 21-51%; static/real 0.96 (layout, not motion).
- Stuck rows by Mario screen column: 2.97 at col 0-6, 0.35 at col 6-14, 7.9-9.4 when he is back at the pipe (col 24-50).
- Counterweight of 349/367 at the pipe foot: the only pipe-base unit in this set that favours R+A+B.
- Images: `img/u335.png`, `img/z335_top.png`.

### Unit 349: tall pipe in the centre-right of the screen (LOW / stuck (100% of LOW); confidence high)
- **Firing**: all 84.0% (n 11042, 24 episodes) | LOW 100.0% | MID 76.3% | HIGH 4.5%. When active: mean 13.40, p90 15.15, max 32.78 (mean in LOW 13.62, in HIGH 3.60). Bias b7 -0.057.
- **Where (mean act per 50-x bin, all rows)**: 550: 9.6 | 600: 13.7 (n7821, 7614 stuck) | 650: 8.3 | 700: 14.8 | 800: 11.8 (n1899, 1705 stuck) | 850: 15.0; outside the time-out episodes: 500: 6.9 | 550: 9.9 | 650: 7.7 | 700: 14.3 | 800: 9.2 | 850: 14.5. Activation mass: stuck rows 86%, time-out episodes 89%, LOW 97%, HIGH 0%. corr with Qmax -0.90, with x-speed -0.79, with Mario screen col -0.68.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (5,3) 5.19 [+4.07], (4,3) 4.88 [+0.19], (5,4) 4.25 [+3.71]; drive + (5,4) +3.72, (5,3) +3.52, (6,3) +2.82; drive - (1,6) -0.62, (1,3) -0.33. Occlusion best patch (median of 12 top rows) at picture row 52, col 52 (Mario col +15), removes 44%. Motion: static/real 1.00, reversed/real 0.89.
- **Detects**: the lip of a tall pipe at picture row ~50, col ~45-55 (pipe 3/4 whenever the camera is locked in front of them; pipe 2 weaker); 26-33 with Mario at the pipe foot, ~14 after he retreats to the left edge.
- **Output**: centered W9 favours L+A+B +0.24 (x act +3.26), L+A +0.17 (x act +2.25); disfavours R+A+B -1.05 (x act -14.09), R+B -0.18 (x act -2.41). R+A+B-R+B -0.87, R+A-R +0.04, L+A+B-R+A+B +1.29; common shift -0.254 x act (-3.41). Flips 96% of its active policy rows (L+A+B instead of R+A+B 4835, A instead of R+A+B 3786).
- All 12 top rows: pipe 3 (x 695-722) or pipe 4 (x 888-898) directly in front of Mario. Best occlusion patch = pipe lip (row 52, col 52) in 9/12 rows, removing 34-80%; static/real 1.00 (pure layout).
- Weak rows: pipe 2 seen from x 445-541 (4.7-8.7), pipe 4 from the left edge (x 812: 12.0), Mario mid-jump at pipe 3 (x 695: 4.2).
- Stuck rows: on in 100% at every Mario screen position (13.96 at col 0-6, 21.1 at col 32-50).
- Images: `img/u349.png`.

### Unit 367: tall pipe in the centre (twin of 349) (LOW / stuck (100% of LOW); confidence high)
- **Firing**: all 82.9% (n 10899, 22 episodes) | LOW 99.9% | MID 53.5% | HIGH 4.0%. When active: mean 7.84, p90 8.98, max 18.16 (mean in LOW 7.91, in HIGH 2.65). Bias b7 -0.107.
- **Where (mean act per 50-x bin, all rows)**: 550: 5.6 | 600: 8.1 (n7821, 7614 stuck) | 650: 4.2 | 700: 8.8 | 800: 6.0 (n1899, 1705 stuck) | 850: 9.4; outside the time-out episodes: 500: 4.0 | 550: 5.9 | 600: 4.4 | 700: 8.1 | 800: 6.4 | 850: 9.2. Activation mass: stuck rows 86%, time-out episodes 88%, LOW 97%, HIGH 0%. corr with Qmax -0.85, with x-speed -0.77, with Mario screen col -0.65.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (5,3) 3.13 [+2.84], (5,2) 2.73 [+2.19], (6,2) 2.42 [-0.56]; drive + (5,2) +2.54, (4,5) +2.44, (5,3) +1.94; drive - (0,4) -0.91, (4,3) -0.61. Occlusion best patch (median of 12 top rows) at picture row 52, col 45 (Mario col +9), removes 66%. Motion: static/real 1.01, reversed/real 0.92.
- **Detects**: same pipe-lip feature as 349 (r = 0.95), a bit more focused on the lip itself; ~8 in the stuck loops, 15-18 at the pipe foot.
- **Output**: centered W9 favours L+A +0.14 (x act +1.09), L +0.13 (x act +0.99); disfavours R+A+B -0.73 (x act -5.69), R+B -0.13 (x act -1.01). R+A+B-R+B -0.60, R+A-R +0.13, L+A+B-R+A+B +0.85; common shift -0.081 x act (-0.63). Flips 96% of its active policy rows (L+A+B instead of R+A+B 4747, A instead of R+A+B 3734).
- Best occlusion patch = pipe lip (row 52, col 38-45) in 11/12 top rows, removing 41-82%; static/real 1.01.
- Top rows x 594 (pipe 2), 705-722, 883-896. Stuck rows: 8.2 (Mario at the left edge) vs 11.7 (Mario back at the pipe).
- Unlike 349 it slightly favours R+A over R (RA-R +0.13).
- Images: `img/u367.png`.

### Unit 471: running at the scroll column (generic) (HIGH (100% of HIGH); confidence high (regime) / medium (exact feature))
- **Firing**: all 22.6% (n 2964, 30 episodes) | LOW 4.6% | MID 76.3% | HIGH 100.0%. When active: mean 22.31, p90 35.37, max 48.44 (mean in LOW 12.23, in HIGH 26.42). Bias b7 +0.368.
- **Where (mean act per 50-x bin, all rows)**: 150: 35.0 | 300: 40.7 | 1150: 34.1 (n17) | 1200: 39.5 | 1250: 36.2 (n11) | 1500: 35.5 (n5). Activation mass: stuck rows 0%, time-out episodes 15%, LOW 9%, HIGH 82%. corr with Qmax +0.93, with x-speed +0.83, with Mario screen col +0.74.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,3) 3.23 [+0.84], (6,6) 2.52 [+1.80], (6,4) 2.48 [+1.32]; drive + (5,2) +4.67, (5,4) +3.67, (5,3) +2.80; drive - (3,3) -0.80, (0,4) -0.66. Occlusion best patch (median of 12 top rows) at picture row 66, col 31 (Mario col -6), removes 24%. Motion: static/real 0.79, reversed/real 0.37.
- **Detects**: Mario running right at the scroll-lock column (picture col ~37) over open ground; highest at x 300-335 (first-Goomba approach), 1150-1250, 1500-1600; fades at pipe bases.
- **Output**: centered W9 favours R+A+B +0.09 (x act +2.04), R+A +0.04 (x act +0.81); disfavours L+A -0.05 (x act -1.10), L+A+B -0.04 (x act -0.80). R+A+B-R+B +0.09, R+A-R +0.04, L+A+B-R+A+B -0.13; common shift +0.130 x act (+2.90). Flips 36% of its active policy rows (R+A+B instead of L+A 188, R+A+B instead of R+B 163).
- Best occlusion patch: ground level just behind Mario (row 66, col 31) in 9/12 top rows, only 19-29% each (distributed).
- Direction-of-motion sensitive: reversed frames keep 37%, static frames 79%. Active in 1 of 9383 stuck rows; r = -0.90 with 349.
- Less tied to the scroll column than its cluster: non-stuck rows 21.7 at screen col 36-42, 7.7-14.1 elsewhere (e.g. at the level start).
- Images: `img/u471.png`.

### Unit 343: airborne + scrolling, peak just past the first Goomba (HIGH (90%); confidence medium)
- **Firing**: all 21.9% (n 2874, 30 episodes) | LOW 8.1% | MID 32.6% | HIGH 89.6%. When active: mean 9.63, p90 21.79, max 39.03 (mean in LOW 0.39, in HIGH 14.37). Bias b7 +0.274.
- **Where (mean act per 50-x bin, all rows)**: 150: 18.6 | 300: 27.4 | 350: 22.7 | 1500: 30.2 (n5) | 1550: 25.5 (n6) | 1600: 29.1 (n4). Activation mass: stuck rows 1%, time-out episodes 18%, LOW 1%, HIGH 96%. corr with Qmax +0.85, with x-speed +0.70, with Mario screen col +0.62.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,3) 3.57 [+0.02], (6,6) 3.43 [+2.18], (5,4) 3.24 [-1.42]; drive + (6,3) +3.24, (5,4) +2.78, (6,6) +1.20; drive - (4,3) -1.44, (0,4) -0.87. Occlusion best patch (median of 12 top rows) at picture row 17, col 31 (Mario col -6), removes 38%. Motion: static/real 0.21, reversed/real -0.47.
- **Detects**: Mario high in the air while the screen scrolls, peaking right after he clears the first Goomba (x 327-349); also x ~150 and 1500-1600.
- **Output**: centered W9 favours R+A+B +0.13 (x act +1.21), A +0.03 (x act +0.25); disfavours R -0.07 (x act -0.65), L+A+B -0.05 (x act -0.49). R+A+B-R+B +0.13, R+A-R +0.04, L+A+B-R+A+B -0.18; common shift +0.189 x act (+1.82). Flips 19% of its active policy rows (R+A+B instead of R+B 124, noop instead of up 80).
- Strongly motion-dependent: static frames keep 21%, reversed order gives -47%. Weakly on (<= 4.2) in 7% of stuck rows.
- Best occlusion patch = the cloud at the top centre (row 17, col 31-38) in 12/12 top rows (26-45%): scrolling scenery is a cue; the rest is spread over the ground.
- ep 17 pass: 1.7 at x298, 24.4 at x310, 32-35 at x322-333 (Mario over and past the Goomba).
- Images: `img/u343.png`, `img/z343_top.png`.

### Unit 79: running cluster (scroll column + motion) (HIGH (100%); confidence high (regime) / low (what separates it from its twins))
- **Firing**: all 18.2% (n 2396, 30 episodes) | LOW 0.4% | MID 53.5% | HIGH 99.9%. When active: mean 22.00, p90 36.06, max 44.28 (mean in LOW 1.63, in HIGH 24.34). Bias b7 +0.343.
- **Where (mean act per 50-x bin, all rows)**: 150: 33.9 | 300: 35.2 | 350: 34.1 | 1500: 42.7 (n5) | 1550: 33.9 (n6) | 1600: 37.1 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 95%. corr with Qmax +0.94, with x-speed +0.84, with Mario screen col +0.73.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,3) 3.55 [+1.61], (6,1) 3.54 [+2.21], (6,0) 3.52 [+2.54]; drive + (5,4) +6.91, (6,3) +4.96, (5,3) +3.85; drive - (3,3) -1.29, (4,3) -0.89. Occlusion best patch (median of 12 top rows) at picture row 73, col 31 (Mario col -6), removes 26%. Motion: static/real 0.51, reversed/real 0.08.
- **Detects**: Mario running right at the scroll column; same feature as 480/179/234/389 (r 0.98-1.00).
- **Output**: centered W9 favours L+A +0.10 (x act +2.15), R+A +0.02 (x act +0.53); disfavours R+B -0.10 (x act -2.15), R -0.03 (x act -0.75). R+A+B-R+B +0.11, R+A-R +0.06, L+A+B-R+A+B +0.00; common shift +0.196 x act (+4.31). Flips 35% of its active policy rows (R+A+B instead of R+B 269, noop instead of R+B 196).
- Best occlusion patches on the ground at/behind Mario (rows 73-80) in 11/12 top rows (17-107%). static 0.51, reversed 0.08.
- Non-stuck rows: 19.9 when Mario is at screen col 36-42 vs 3.8-5.7 elsewhere.
- Images: `img/u79.png`.

### Unit 170: running cluster (scroll column + motion) (HIGH (100%); confidence high (regime) / low (distinction))
- **Firing**: all 18.1% (n 2379, 30 episodes) | LOW 0.1% | MID 56.9% | HIGH 99.5%. When active: mean 21.47, p90 33.44, max 47.03 (mean in LOW 4.24, in HIGH 22.97). Bias b7 +0.336.
- **Where (mean act per 50-x bin, all rows)**: 300: 38.4 | 350: 32.7 | 1200: 33.3 | 1250: 37.1 (n11) | 1500: 38.2 (n5) | 1600: 34.6 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 92%. corr with Qmax +0.93, with x-speed +0.82, with Mario screen col +0.72.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,0) 3.48 [+2.43], (6,1) 2.90 [+1.58], (6,3) 2.75 [+1.07]; drive + (5,4) +5.46, (6,3) +4.40, (5,3) +3.28; drive - (3,3) -0.97, (0,4) -0.74. Occlusion best patch (median of 12 top rows) at picture row 34, col 31 (Mario col -6), removes 23%. Motion: static/real 0.69, reversed/real 0.33.
- **Detects**: Mario running right at the scroll column (r 0.98-0.99 with 280/102/480/389).
- **Output**: centered W9 favours L +0.06 (x act +1.23), L+A +0.05 (x act +1.15); disfavours R+A -0.10 (x act -2.17), up -0.03 (x act -0.58). R+A+B-R+B -0.01, R+A-R -0.10, L+A+B-R+A+B +0.01; common shift +0.178 x act (+3.82). Flips 24% of its active policy rows (noop instead of R+A 142, L+A instead of R+A 88).
- Best occlusion: top-centre cloud (6/12) or ground near Mario (5/12), 14-34% each. static 0.69, reversed 0.33.
- The only cluster member that disfavours R+A (-0.10) and favours L/L+A.
- Images: `img/u170.png`.

### Unit 389: running cluster (scroll column + motion) (HIGH (100%); confidence high (regime) / low (distinction))
- **Firing**: all 17.8% (n 2345, 30 episodes) | LOW 0.2% | MID 47.6% | HIGH 99.9%. When active: mean 20.23, p90 32.36, max 47.53 (mean in LOW 3.56, in HIGH 22.04). Bias b7 +0.352.
- **Where (mean act per 50-x bin, all rows)**: 300: 37.3 | 350: 29.4 | 1200: 36.8 | 1250: 33.7 (n11) | 1500: 38.1 (n5) | 1600: 31.8 (n4); outside the time-out episodes: 150: 28.9 | 300: 37.1 | 1200: 36.8 | 1250: 33.7 (n11) | 1500: 38.1 (n5) | 1600: 31.8 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 95%. corr with Qmax +0.94, with x-speed +0.81, with Mario screen col +0.70.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,3) 2.97 [+1.57], (6,0) 2.71 [+2.02], (6,1) 2.69 [+1.59]; drive + (5,4) +5.66, (6,3) +4.67, (5,3) +3.46; drive - (3,3) -1.44, (4,3) -0.71. Occlusion best patch (median of 12 top rows) at picture row 66, col 31 (Mario col -6), removes 23%. Motion: static/real 0.67, reversed/real 0.40.
- **Detects**: Mario running right at the scroll column (r 0.98-0.99 with 179/480/234/79).
- **Output**: centered W9 favours R+A +0.04 (x act +0.73), noop +0.04 (x act +0.72); disfavours L+A+B -0.09 (x act -1.78), L+B -0.03 (x act -0.57). R+A+B-R+B +0.01, R+A-R +0.01, L+A+B-R+A+B -0.10; common shift +0.164 x act (+3.33). Flips 22% of its active policy rows (noop instead of L+B 119, noop instead of L+A 61).
- Best occlusion: ground/hill near and behind Mario (8/12), cloud (2/12), 13-35% each. static 0.67, reversed 0.40.
- Output almost flat except L+A+B -0.09.
- Images: `img/u389.png`.

### Unit 92: running cluster (scroll column + motion) (HIGH (99%); confidence high (regime) / low (distinction))
- **Firing**: all 17.4% (n 2292, 30 episodes) | LOW 0.1% | MID 44.9% | HIGH 98.7%. When active: mean 21.52, p90 36.30, max 46.19 (mean in LOW 3.29, in HIGH 23.34). Bias b7 +0.250.
- **Where (mean act per 50-x bin, all rows)**: 100: 29.5 | 150: 36.6 | 300: 33.6 | 350: 33.2 | 1500: 39.8 (n5) | 1600: 34.3 (n4); outside the time-out episodes: 150: 36.4 | 200: 29.5 | 300: 33.3 | 350: 32.5 | 1500: 39.8 (n5) | 1600: 34.3 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 96%. corr with Qmax +0.92, with x-speed +0.79, with Mario screen col +0.69.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,0) 4.45 [+2.11], (6,1) 4.38 [+1.93], (6,6) 3.89 [+3.41]; drive + (6,3) +6.68, (5,4) +5.94, (5,2) +3.19; drive - (0,4) -1.41, (0,6) -1.24. Occlusion best patch (median of 12 top rows) at picture row 73, col 42 (Mario col +5), removes 28%. Motion: static/real 0.57, reversed/real 0.28.
- **Detects**: Mario running right at the scroll column; top rows on open ground with bushes (x 161-180) and x 349-363.
- **Output**: centered W9 favours L+A+B +0.06 (x act +1.35), L+B +0.04 (x act +0.95); disfavours down -0.05 (x act -1.06), L+A -0.04 (x act -0.94). R+A+B-R+B -0.07, R+A-R +0.03, L+A+B-R+A+B +0.10; common shift +0.240 x act (+5.17). Flips 26% of its active policy rows (R+B instead of R+A+B 115, R+B instead of noop 92).
- Best occlusion: ground ahead of Mario (row 73, col 45) in 6/12 rows, 23-35%. static 0.57, reversed 0.28. r 0.99 with 310/234.
- Images: `img/u92.png`.

### Unit 310: running cluster, cloud-cued (scroll column + motion) (HIGH (98%); confidence high (regime) / low (distinction))
- **Firing**: all 16.9% (n 2224, 30 episodes) | LOW 0.1% | MID 34.4% | HIGH 98.4%. When active: mean 20.08, p90 33.19, max 45.50 (mean in LOW 2.74, in HIGH 21.48). Bias b7 +0.214.
- **Where (mean act per 50-x bin, all rows)**: 150: 30.5 | 300: 34.9 | 350: 29.6 | 1250: 29.1 (n11) | 1500: 37.1 (n5) | 1600: 36.9 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 97%. corr with Qmax +0.93, with x-speed +0.79, with Mario screen col +0.68.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,1) 4.06 [+2.01], (6,6) 3.99 [+3.01], (6,0) 3.88 [+1.91]; drive + (6,3) +5.36, (5,4) +5.12, (5,3) +3.20; drive - (0,4) -1.22, (0,6) -1.01. Occlusion best patch (median of 12 top rows) at picture row 17, col 31 (Mario col -6), removes 30%. Motion: static/real 0.36, reversed/real -0.26.
- **Detects**: Mario running right at the scroll column; like 343 it is keyed on the top-centre cloud at x 333-349.
- **Output**: centered W9 favours noop +0.05 (x act +1.03), R+A+B +0.04 (x act +0.70); disfavours R+A -0.07 (x act -1.39), R+B -0.02 (x act -0.36). R+A+B-R+B +0.05, R+A-R -0.07, L+A+B-R+A+B -0.04; common shift +0.235 x act (+4.72). Flips 29% of its active policy rows (noop instead of R+A 112, R+A+B instead of R+B 95).
- Best occlusion = top-centre cloud (row 17, col 31) in 8/12 top rows (26-38%). static 0.36, reversed -0.26 (most direction-selective of the cluster). r 0.99 with 92, 0.94 with 343.
- Images: `img/u310.png`.

### Unit 411: airborne beside floating bricks (HIGH (69%); confidence medium)
- **Firing**: all 16.1% (n 2115, 30 episodes) | LOW 4.4% | MID 41.5% | HIGH 68.8%. When active: mean 8.03, p90 17.83, max 30.77 (mean in LOW 2.18, in HIGH 10.37). Bias b7 +0.171.
- **Where (mean act per 50-x bin, all rows)**: 300: 18.0 | 350: 17.9 | 1200: 20.4 | 1250: 22.6 (n11) | 1300: 18.1 (n9) | 1350: 18.2 (n9). Activation mass: stuck rows 0%, time-out episodes 15%, LOW 6%, HIGH 86%. corr with Qmax +0.70, with x-speed +0.59, with Mario screen col +0.51.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,6) 2.79 [-1.88], (5,3) 2.35 [-0.75], (0,1) 2.14 [+1.21]; drive + (5,4) +4.88, (5,2) +2.68, (5,3) +2.33; drive - (4,1) -0.89, (6,5) -0.81. Occlusion best patch (median of 12 top rows) at picture row 52, col 45 (Mario col +8), removes 20%. Motion: static/real 1.27, reversed/real 1.09.
- **Detects**: Mario in the air at the height of floating brick/?-block rows, right next to them (x 244-367, 1210-1360).
- **Output**: centered W9 favours L+A+B +0.03 (x act +0.26), L+A +0.03 (x act +0.22); disfavours R+A+B -0.16 (x act -1.25), R+B -0.01 (x act -0.11). R+A+B-R+B -0.14, R+A-R +0.00, L+A+B-R+A+B +0.19; common shift +0.304 x act (+2.45). Flips 12% of its active policy rows (R+B instead of R+A+B 56, A instead of R+A+B 35).
- Not motion-driven (static 1.27): a layout feature. Best occlusion patch mid-height right of Mario (row 52, col 38-45) in 7/12, only 15-45% (diffuse over the bricks).
- 0 at the level start and in the 600-900 pipe zone; drops to 0.6 when A has been held >= 9 decisions (7.6 with no A held).
- Images: `img/u411.png`, `img/z411_top.png`.

### Unit 213: bush on the ground ahead (HIGH (77%); confidence medium)
- **Firing**: all 15.3% (n 2016, 30 episodes) | LOW 2.8% | MID 24.2% | HIGH 77.3%. When active: mean 6.35, p90 11.11, max 21.83 (mean in LOW 1.92, in HIGH 7.28). Bias b7 -0.125.
- **Where (mean act per 50-x bin, all rows)**: 0: 9.4 | 100: 9.0 | 150: 9.9 | 1000: 10.6 | 1050: 10.2 | 1600: 10.3 (n4). Activation mass: stuck rows 0%, time-out episodes 15%, LOW 4%, HIGH 90%. corr with Qmax +0.75, with x-speed +0.63, with Mario screen col +0.50.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,2) 3.23 [+1.55], (6,1) 2.78 [+0.37], (5,3) 2.74 [-1.61]; drive + (5,3) +6.54, (5,2) +3.61, (4,5) +2.66; drive - (1,1) -0.67, (0,2) -0.61. Occlusion best patch (median of 12 top rows) at picture row 73, col 52 (Mario col +15), removes 74%. Motion: static/real 0.13, reversed/real -0.11.
- **Detects**: a bush (white-topped bump on the ground) 15-22 px ahead of Mario while he runs/jumps (x 130-191, 807-810, 1658).
- **Output**: centered W9 favours R+B +0.20 (x act +1.30), noop +0.05 (x act +0.31); disfavours L+A -0.10 (x act -0.62), L+A+B -0.08 (x act -0.48). R+A+B-R+B -0.16, R+A-R -0.11, L+A+B-R+A+B -0.12; common shift -0.224 x act (-1.43). Flips 30% of its active policy rows (R+B instead of L+B 96, noop instead of L+B 84).
- Occluding the bush patch (row 73, col 45-59) removes 68-97% in 9/12 top rows (zoom img/z213_top.png).
- Motion-dependent (static 0.13, reversed -0.11). Mostly early level (bins 0-200) and x 1000-1050.
- Images: `img/u213.png`, `img/z213_top.png`.

### Unit 227: airborne with an enemy just ahead/below (HIGH (82%); confidence medium)
- **Firing**: all 13.5% (n 1775, 30 episodes) | LOW 0.0% | MID 16.8% | HIGH 81.8%. When active: mean 8.40, p90 15.23, max 27.16 (mean in LOW 0.00, in HIGH 8.70). Bias b7 +0.118.
- **Where (mean act per 50-x bin, all rows)**: 100: 10.5 | 250: 11.0 | 300: 9.5 | 750: 18.6 | 900: 14.4 | 950: 16.4. Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 98%. corr with Qmax +0.76, with x-speed +0.63, with Mario screen col +0.56.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,6) 3.94 [+3.05], (6,0) 3.55 [+1.80], (6,3) 2.92 [+2.08]; drive + (6,3) +6.48, (5,4) +3.94, (5,5) +3.24; drive - (4,3) -1.63, (4,5) -1.34. Occlusion best patch (median of 12 top rows) at picture row 73, col 38 (Mario col +1), removes 69%. Motion: static/real 0.37, reversed/real -0.49.
- **Detects**: Mario airborne (often with A held long) with a Goomba on the ground just ahead or below: first Goomba (x 290-299), Goombas between pipes 3-4 (x 776-792) and after pipe 4 (x 954-968).
- **Output**: centered W9 favours R+A +0.37 (x act +3.11), up +0.05 (x act +0.38); disfavours R+A+B -0.28 (x act -2.32), R+B -0.17 (x act -1.44). R+A+B-R+B -0.10, R+A-R +0.36, L+A+B-R+A+B +0.29; common shift +0.204 x act (+1.72). Flips 30% of its active policy rows (noop instead of R+B 95, R+B instead of R+A+B 67).
- Best occlusion patch at ground level at/just ahead of Mario (rows 66-80, cols 38-45) in 10/12 top rows, removing 39-142%.
- Motion-dependent (static 0.37, reversed -0.49). Mean 13.9 (91% on) when A has been held >= 9 decisions vs 6.5 with no A held.
- ep 17 pass: 16-24 at x 286-310 (over the Goomba); ep 8 death: 6-15 during the early jump (x 194-266), 0 afterwards.
- Images: `img/u227.png`, `img/z227_top.png`.

### Unit 429: first-Goomba approach scene (hill cue) (HIGH (76%); confidence medium)
- **Firing**: all 12.8% (n 1678, 30 episodes) | LOW 0.0% | MID 18.7% | HIGH 76.4%. When active: mean 21.38, p90 41.60, max 61.97 (mean in LOW 23.06, in HIGH 21.65). Bias b7 -0.151.
- **Where (mean act per 50-x bin, all rows)**: 250: 39.2 | 300: 43.4 | 350: 34.2 | 1250: 34.2 (n11) | 1500: 43.1 (n5) | 1600: 38.0 (n4). Activation mass: stuck rows 0%, time-out episodes 17%, LOW 0%, HIGH 95%. corr with Qmax +0.74, with x-speed +0.69, with Mario screen col +0.60.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,0) 5.78 [+3.66], (6,2) 4.90 [+2.05], (6,1) 3.90 [+1.79]; drive + (5,3) +8.65, (6,3) +6.97, (5,4) +6.09; drive - (4,3) -1.31, (3,3) -1.05. Occlusion best patch (median of 12 top rows) at picture row 66, col 31 (Mario col -6), removes 50%. Motion: static/real 0.32, reversed/real 0.37.
- **Detects**: Mario at the scroll column (only fires at screen col 36-42) approaching the first Goomba, x 255-310 (also 1200-1250, 1500-1600), mostly airborne; keyed on the small hill just behind Mario.
- **Output**: centered W9 favours L+A +0.12 (x act +2.48), R+A +0.11 (x act +2.42); disfavours R+A+B -0.22 (x act -4.63), R+B -0.18 (x act -3.87). R+A+B-R+B -0.04, R+A-R +0.14, L+A+B-R+A+B +0.31; common shift -0.594 x act (-12.70). Flips 38% of its active policy rows (noop instead of R+B 132, noop instead of R+A+B 87).
- Best occlusion patch = small hill top (row 66, col 31) in 9/12 top rows (41-65%), the ground below it in 2/12 (>100%).
- Largest activations in this set (max 62). Motion-dependent (static 0.32, reversed 0.37).
- ep 17 pass: 46-56 at x 274-310 (airborne approach); ep 8 death: 37-38 at x 230-266.
- Images: `img/u429.png`, `img/z429_top.png`.

### Unit 15: first-Goomba scene (left-bush cue) (HIGH (68%); confidence medium-low)
- **Firing**: all 11.5% (n 1512, 30 episodes) | LOW 0.0% | MID 18.2% | HIGH 68.5%. When active: mean 11.42, p90 24.48, max 39.34 (mean in LOW 16.14, in HIGH 11.70). Bias b7 -0.111.
- **Where (mean act per 50-x bin, all rows)**: 250: 22.9 | 300: 25.4 | 1200: 23.7 | 1250: 20.1 (n11) | 1500: 14.6 (n5) | 1600: 23.0 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 95%. corr with Qmax +0.66, with x-speed +0.59, with Mario screen col +0.49.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,2) 4.35 [+1.85], (6,3) 4.19 [+2.49], (6,0) 3.98 [+1.87]; drive + (5,3) +10.33, (5,4) +5.16, (5,2) +3.35; drive - (3,3) -2.05, (4,4) -0.86. Occlusion best patch (median of 12 top rows) at picture row 73, col 14 (Mario col -23), removes 44%. Motion: static/real 0.68, reversed/real -0.06.
- **Detects**: the same x 269-314 scene as 429 (also x 1238-1244), keyed on the bush at the far-left of the ground (picture col ~10) and the hill.
- **Output**: centered W9 favours R+A+B +0.48 (x act +5.43), R+B +0.13 (x act +1.44); disfavours L+A+B -0.13 (x act -1.50), noop -0.10 (x act -1.12). R+A+B-R+B +0.35, R+A-R -0.03, L+A+B-R+A+B -0.61; common shift -0.455 x act (-5.20). Flips 35% of its active policy rows (R+B instead of noop 185, R+A+B instead of noop 67).
- Best occlusion patch = far-left ground/bush (row 73, col 10) in 6/12 top rows (39-53%): a scenery 'place' cue rather than the Goomba itself. r 0.90 with 429.
- Motion-dependent: reversed order kills it (-0.06), static 0.68.
- Images: `img/u15.png`, `img/z15_top.png`.

### Unit 89: high long jump (A held) while scrolling (HIGH (58%); confidence medium-low)
- **Firing**: all 9.6% (n 1267, 30 episodes) | LOW 0.0% | MID 12.3% | HIGH 58.3%. When active: mean 8.55, p90 16.51, max 26.53 (mean in LOW 0.00, in HIGH 8.64). Bias b7 -0.112.
- **Where (mean act per 50-x bin, all rows)**: 150: 9.1 | 750: 14.8 | 900: 8.9 | 1500: 16.7 (n5) | 1550: 10.7 (n6) | 1600: 21.6 (n4). Activation mass: stuck rows 0%, time-out episodes 16%, LOW 0%, HIGH 96%. corr with Qmax +0.58, with x-speed +0.56, with Mario screen col +0.51.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,3) 4.20 [+3.47], (6,0) 3.81 [+2.65], (6,2) 3.35 [+1.99]; drive + (6,3) +6.60, (5,3) +2.99, (6,6) +2.39; drive - (0,4) -1.01, (0,2) -0.82. Occlusion best patch (median of 12 top rows) at picture row 66, col 38 (Mario col +1), removes 67%. Motion: static/real 0.16, reversed/real -0.09.
- **Detects**: Mario high in a long-held jump at the scroll column, mostly between pipes 3 and 4 over the hill/Goombas (x 748-818), also x 1610, 349, 191.
- **Output**: centered W9 favours R+B +0.13 (x act +1.10), up +0.03 (x act +0.29); disfavours R+A -0.20 (x act -1.71), L+B -0.04 (x act -0.31). R+A+B-R+B -0.15, R+A-R -0.23, L+A+B-R+A+B +0.03; common shift -0.702 x act (-6.00). Flips 34% of its active policy rows (noop instead of R+A 104, L+A instead of R+A 71).
- Mean 10.8 (90% on) when A has been held >= 9 decisions vs 4.6 (56%) with no A held.
- Best occlusion patch at Mario / just below him (rows 66-73, cols 31-38) in 9/12 top rows; motion-dependent (static 0.16).
- Images: `img/u89.png`, `img/z89_top.png`.

### Unit 370: drop ahead/below: pit edge, pipe top (MID/HIGH (34% of HIGH); confidence low-medium)
- **Firing**: all 7.3% (n 966, 30 episodes) | LOW 1.4% | MID 22.5% | HIGH 33.6%. When active: mean 4.84, p90 9.91, max 15.78 (mean in LOW 0.47, in HIGH 6.00). Bias b7 +0.153.
- **Where (mean act per 50-x bin, all rows)**: 0: 5.7 | 50: 8.3 | 750: 5.2 | 900: 8.3 | 1000: 5.0 | 1050: 9.0. Activation mass: stuck rows 1%, time-out episodes 16%, LOW 2%, HIGH 89%. corr with Qmax +0.46, with x-speed +0.28, with Mario screen col +0.25.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,3) 3.60 [-0.84], (5,2) 3.09 [+1.26], (5,4) 2.57 [+0.63]; drive + (4,6) +2.63, (6,3) +2.48, (6,2) +1.58; drive - (5,2) -1.07, (3,3) -0.67. Occlusion best patch (median of 12 top rows) at picture row 59, col 38 (Mario col +1), removes 61%. Motion: static/real 0.78, reversed/real 0.21.
- **Detects**: Mario at the scroll column with a drop ahead or below: running to the first pit (x 1000-1110, ~14 at the edge), standing on/leaving the top of pipes 3/4 (x 733-749, 933-935); also x 50-100.
- **Output**: centered W9 favours L+A +0.14 (x act +0.67), L+A+B +0.09 (x act +0.45); disfavours R+B -0.13 (x act -0.61), R+A -0.12 (x act -0.60). R+A+B-R+B +0.10, R+A-R -0.16, L+A+B-R+A+B +0.12; common shift +0.389 x act (+1.88). Flips 12% of its active policy rows (noop instead of R+B 32, L+A instead of R+A 16).
- Occlusion mixed: the pipe under Mario (row 52, col 38-45), far-left ground (col 10), a cloud; best patch removes 34-120%.
- ep 26: 5-14 while Mario runs to the pit holding A (R+A+B x 1007-1110), then falls in at x 1122.
- Images: `img/u370.png`, `img/z370_top.png`.

### Unit 329: pipe-2 approach place cell (cloud cue) (LOW-ish (pipe-2 stalls); confidence medium)
- **Firing**: all 6.7% (n 879, 30 episodes) | LOW 4.3% | MID 19.3% | HIGH 15.3%. When active: mean 6.92, p90 10.90, max 17.05 (mean in LOW 8.66, in HIGH 4.74). Bias b7 -0.078.
- **Where (mean act per 50-x bin, all rows)**: 450: 5.1 | 500: 6.5 | 550: 3.1; outside the time-out episodes: 450: 5.7 | 500: 6.9 | 550: 3.1 | 600: 3.6. Activation mass: stuck rows 0%, time-out episodes 6%, LOW 65%, HIGH 24%. corr with Qmax +0.05, with x-speed +0.05, with Mario screen col +0.15.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (0,2) 4.25 [+3.67], (6,1) 3.42 [+2.04], (6,0) 2.73 [+2.46]; drive + (4,3) +3.37, (0,2) +3.11, (0,3) +3.08; drive - (5,0) -1.50, (0,0) -0.59. Occlusion best patch (median of 12 top rows) at picture row 17, col 45 (Mario col +8), removes 71%. Motion: static/real 0.45, reversed/real 0.70.
- **Detects**: the screen at the pipe-2 approach (x 575-621): a cloud at the top centre (row ~17, col ~45) is the decisive cue.
- **Output**: centered W9 favours L+A+B +0.14 (x act +0.94), L+A +0.12 (x act +0.81); disfavours R+A+B -0.30 (x act -2.10), R+B -0.11 (x act -0.75). R+A+B-R+B -0.19, R+A-R +0.11, L+A+B-R+A+B +0.44; common shift -0.311 x act (-2.15). Flips 44% of its active policy rows (A instead of R+A+B 85, L+B instead of R+A+B 60).
- Occluding that cloud patch removes 43-103% in 11/12 top rows; static 0.45.
- 65% of its activation mass is in LOW rows (pipe-2 stalls of died episodes e2, e10, e6, e12, e26, e22); none in the stuck loops.
- Images: `img/u329.png`.

### Unit 510: start screen / Mario low-left with A released (rare (start of level); confidence medium)
- **Firing**: all 2.4% (n 317, 30 episodes) | LOW 0.0% | MID 13.9% | HIGH 11.5%. When active: mean 5.94, p90 8.81, max 18.97 (mean in LOW 3.14, in HIGH 5.35). Bias b7 -0.076.
- **Where (mean act per 50-x bin, all rows)**: 0: 5.7 | 1350: 2.9 (n9) | 1400: 2.7 (n10); outside the time-out episodes: 0: 6.1 | 400: 1.9 | 1350: 2.9 (n9) | 1400: 2.7 (n10). Activation mass: stuck rows 0%, time-out episodes 3%, LOW 0%, HIGH 67%. corr with Qmax +0.18, with x-speed +0.03, with Mario screen col +0.06.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,0) 5.04 [-2.00], (0,3) 3.92 [-0.55], (6,1) 3.54 [-0.75]; drive + (4,4) +13.70, (5,4) +8.96, (4,3) +8.08; drive - (6,3) -1.11, (4,1) -0.99. Occlusion best patch (median of 12 top rows) at picture row 48, col 34 (Mario col +18), removes 100%. Motion: static/real 0.99, reversed/real 0.94.
- **Detects**: the level-start screen (camera at 0, Mario at the far left next to the big hill, x 0-103) and Mario low on the left half near pipe 1 (x 395-435); 80% of its active rows had no A in the previous decision.
- **Output**: centered W9 favours R+A +0.17 (x act +0.99), L+A +0.16 (x act +0.93); disfavours R+B -0.35 (x act -2.08), R+A+B -0.34 (x act -2.04). R+A+B-R+B +0.01, R+A-R +0.20, L+A+B-R+A+B +0.46; common shift -0.374 x act (-2.22). Flips 33% of its active policy rows (noop instead of R+B 81, L+A+B instead of R+B 4).
- Occlusion: ground right of the big hill (row 73, col 31) or a cloud (row 24, col 45) in 10/12 rows, each removing 79-204%; not motion-driven (static 0.99).
- Images: `img/u510.png`, `img/z510_top.png`.

### Unit 298: pit under Mario (+ start screen) (rare (events); confidence medium (two modes))
- **Firing**: all 1.7% (n 226, 25 episodes) | LOW 0.1% | MID 7.0% | HIGH 8.8%. When active: mean 7.44, p90 9.13, max 40.12 (mean in LOW 35.72, in HIGH 5.81). Bias b7 -0.083.
- **Where (mean act per 50-x bin, all rows)**: 0: 6.0 | 1100: 7.3 | 1400: 18.0 (n10). Activation mass: stuck rows 0%, time-out episodes 4%, LOW 15%, HIGH 62%. corr with Qmax +0.10, with x-speed +0.01, with Mario screen col +0.03.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (6,0) 5.74 [-3.23], (5,0) 3.75 [-3.43], (5,1) 3.44 [-1.42]; drive + (4,3) +22.34, (5,2) +17.92, (5,3) +14.32; drive - (4,6) -1.77, (4,0) -0.82. Occlusion best patch (median of 12 top rows) at picture row 73, col 31 (Mario col +21), removes 92%. Motion: static/real 0.99, reversed/real 0.90.
- **Detects**: a pit at/under Mario: ramps up as Mario walks to the pit edge and maxes (33-40) while he falls in (ep 17 x1387-1410, ep 26 x1122); secondary ~9 response to the start screen (x 0-111).
- **Output**: centered W9 favours R+A +0.31 (x act +2.31), L+A+B +0.24 (x act +1.80); disfavours R+B -0.22 (x act -1.63), R+A+B -0.18 (x act -1.32). R+A+B-R+B +0.04, R+A-R +0.48, L+A+B-R+A+B +0.42; common shift -0.888 x act (-6.60). Flips 39% of its active policy rows (noop instead of R+B 73, L+A+B instead of R+B 5).
- ep 17: 3.3 at x1387 (Qmax 80) -> 11.8 at x1401 -> 24.6 at x1410 -> 39-40 while falling (Qmax < 0); the net kept choosing R+B.
- Start rows: best occlusion = ground right of the hill (row 73, col 31) in 8/12 (86-103%); pit rows: the HUD score area (row 10, col 17-24, 24-40%) - odd, low confidence. static 0.99.
- Images: `img/u298.png`, `img/z298_top.png`.

### Unit 26: high ?-block up-right of Mario (rare (HIGH); confidence medium-high (location))
- **Firing**: all 0.9% (n 113, 24 episodes) | LOW 0.0% | MID 11.4% | HIGH 2.2%. When active: mean 6.05, p90 14.60, max 34.84 (mean in LOW 4.45, in HIGH 8.35). Bias b7 -0.019.
- **Where (mean act per 50-x bin, all rows)**: 1200: 4.7 | 1650: 9.4 (n8) | 1750: 2.9 (n3). Activation mass: stuck rows 0%, time-out episodes 4%, LOW 2%, HIGH 56%. corr with Qmax +0.09, with x-speed +0.08, with Mario screen col +0.12.
- **Looks at (W7[u] as 64x7x7)**: mass |w|*F(active) top: (4,5) 3.45 [+3.02], (5,5) 3.06 [+1.57], (4,4) 2.90 [+1.99]; drive + (0,4) +1.79, (3,5) +1.66, (0,6) +1.65; drive - (5,3) -1.29, (5,1) -1.10. Occlusion best patch (median of 12 top rows) at picture row 31, col 59 (Mario col +22), removes 53%. Motion: static/real 1.95, reversed/real 0.13.
- **Detects**: a high ?-block (8 blocks up, picture row ~31, col ~59) up and right of Mario: x 279-298 (above the first Goomba), 1226-1228, 1690.
- **Output**: centered W9 favours L+A +0.14 (x act +0.84), R+A +0.12 (x act +0.71); disfavours R+A+B -0.56 (x act -3.42), R+B -0.17 (x act -1.03). R+A+B-R+B -0.40, R+A-R +0.07, L+A+B-R+A+B +0.61; common shift +0.029 x act (+0.17). Flips 16% of its active policy rows (R+B instead of R+A+B 4, R+A instead of R+A+B 3).
- Best occlusion patch = that ?-block (row 31, col 59-66) in 10/12 top rows (47-61%); prefers static frames (static/real 1.95), reversed 0.13.
- ep 8 death: 3.0 at x282, 11.1 at x292 (pushing against R+A+B in the last decisions).
- Images: `img/u26.png`, `img/z26_top.png`.
