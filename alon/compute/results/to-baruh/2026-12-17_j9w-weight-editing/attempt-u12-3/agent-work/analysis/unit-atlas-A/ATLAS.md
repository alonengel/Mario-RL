# Unit atlas A - 23 hidden units of Linear 7 (baseline trace, call 000)

Analyst: unit-atlas-A. Data: `log/calls/000/trace.npz` (13143 rows, 30 games), conv features `work/cache/feat_000.npz` (13053 rebuildable rows; relu(feat@W7[u]+b7[u]) reproduces the recorded hidden values to <= 0.018), `base.npz`. No game play, no fitting, no edits evaluated. Scripts, raw outputs and PNGs are in this folder (`atlas.py`, `corr.py`, `checks.py`, `scroll.py`; `summary_part1-4.txt`, `corr_out.txt`, `checks_out.txt`, `scroll_out.txt`; `img/`).

**Definitions.** LOW = Qmax <= 5 (10526 rows), HIGH = Qmax > 50 (2056 rows), MID = the rest (561). *Loop rows* = rows of the 5 time-limit games (3, 4, 15, 24, 28) from the first time they reach max_x-10 (9450 rows, 99.9% LOW). *f* = fraction of rows with activation > 0; *act* = mean / max activation over active rows; *loop share* = fraction of the unit's summed activation that comes from loop rows. Output: *col* = centered W9 column (W9[:,u] - mean over actions; only differences matter); *typical* = mean act x col; *value* = mean act x mean(W9[:,u]) (shifts all Q equally); *flips* = active policy rows whose argmax changes if this unit's term h_u*W9[:,u] is removed (attribution only; in LOW rows the median Q margin best-second is 0.05 vs 1.18 in HIGH, so LOW flip rates mostly reflect near-ties).

**Spatial grid.** Conv cell (r,c) sees picture rows 8r..8r+35 and cols 8c..8c+35 (centre 8r+17.5). Mario normally stands at picture cols 33-40 -> cells (5..6, 2..3); a pipe or Goomba just in front of him falls in (4..6, 3..4); rows 0-1 = HUD/clouds; col 5-6 = right part of the screen. *Mass* = sum over the 64 channels of |W7| x mean feature (all rows), bracket = signed net contribution of that cell. *Disc* = mean per-cell contribution in active rows minus inactive rows (always-on 148: top vs bottom quartile) = the cells that switch the unit on. Overlays in the montages: red = cell pushes the unit up in that row, blue = down (painted on the 8x8 centre block of each cell).

## Summary table

| unit | group | f all / LOW / HIGH | act mean / max | loop share | detects (short) | conf | favours (col) | disfavours (col) | typical +/- |
|---:|---|---|---|---:|---|---|---|---|---|
| 148 | always-on | 1.00 / 1.00 / 1.00 | 49.5 / 62 | 0.78 | always on; boosted by tall pipe at screen centre | high / med | R+A+B +0.24, R+B +0.02 | L+A+B -0.06, L -0.04 | +12.0 / -3.0 |
| 432 | LOW | 0.88 / 1.00 / 0.30 | 10.3 / 24 | 0.88 | stuck/blocked scene (tall pipe ahead, Goomba contact) | high / med | L+A+B +0.17, L +0.12 | R+A+B -0.38, R+A -0.13 | +1.7 / -3.9 |
| 137 | LOW | 0.85 / 1.00 / 0.14 | 10.3 / 34 | 0.86 | Mario left of a tall pipe (pipe 3/4); pit fall | med | R+A+B +0.52, R+B +0.15 | L+A+B -0.14, L+A -0.12 | +5.4 / -1.5 |
| 244 | LOW | 0.83 / 0.94 / 0.29 | 5.9 / 27 | 0.82 | tall pipe next to Mario, esp. pipe 4 (weaker 137) | med-low | R+A+B +0.28, R+B +0.16 | L+A+B -0.11, L+A -0.09 | +1.6 / -0.7 |
| 486 | HIGH-sit | 0.52 / 0.51 / 0.60 | 1.3 / 17 | 0.22 | open-area running/jumping; tiny elsewhere | low | R+A +0.11, R+B +0.11 | L+A+B -0.13, L+A -0.05 | +0.1 / -0.2 |
| 267 | HIGH-fam | 0.22 / 0.04 / 0.99 | 27.6 / 63 | 0.00 | clear path ahead; Mario airborne over open ground | high / med | R+B +0.06, L+A+B +0.03 | R+A -0.11, up -0.02 | +1.5 / -2.9 |
| 280 | HIGH-fam | 0.19 / 0.00 / 1.00 | 24.5 / 51 | 0.00 | clear path; Mario elevated (first Goomba/bricks) | high / med | up +0.04, noop +0.04 | R+A -0.05, L+A -0.03 | +1.1 / -1.3 |
| 102 | HIGH-fam | 0.18 / 0.00 / 1.00 | 27.0 / 52 | 0.00 | clear path; Mario airborne | high / med | R+B +0.09, R+A +0.04 | R+A+B -0.06, up -0.04 | +2.4 / -1.6 |
| 234 | HIGH-fam | 0.18 / 0.01 / 0.99 | 22.2 / 47 | 0.00 | clear path; Mario airborne over open ground | high / med | R+A+B +0.10, noop +0.03 | L+B -0.04, L+A+B -0.03 | +2.2 / -0.9 |
| 248 | HIGH-fam | 0.18 / 0.00 / 0.99 | 20.2 / 52 | 0.00 | clear path; Mario on/above first brick row | high / med | down +0.04, L+B +0.02 | A -0.04, L+A+B -0.03 | +0.7 / -0.9 |
| 162 | HIGH-fam | 0.17 / 0.00 / 0.99 | 12.2 / 34 | 0.00 | clear path; Mario on/above bricks | high / med | L+A+B +0.11, L+B +0.04 | R+B -0.08, R+A+B -0.07 | +1.3 / -0.9 |
| 447 | HIGH-fam | 0.17 / 0.00 / 0.97 | 19.4 / 56 | 0.00 | clear path; Mario on/above first bricks; R+A+B brake | high / med | noop +0.09, A +0.08 | R+A+B -0.53, R+B -0.06 | +1.7 / -10.2 |
| 307 | HIGH-sit | 0.16 / 0.09 / 0.43 | 4.4 / 21 | 0.03 | Mario airborne before/over pipe 1 (also pipe 4) | low-med | R+B +0.18, down +0.06 | R+A -0.13, L+A+B -0.11 | +0.8 / -0.6 |
| 273 | HIGH-sit | 0.14 / 0.04 / 0.56 | 7.1 / 48 | 0.00 | Mario elevated near block rows | med-low | R+A+B +0.17, R+A +0.04 | L+A+B -0.10, up -0.04 | +1.2 / -0.7 |
| 258 | HIGH-sit | 0.13 / 0.00 / 0.77 | 7.2 / 26 | 0.00 | Mario mid-jump at left-centre, ground below empty | med-low | R+A+B +0.07, L+A+B +0.07 | L+A -0.08, R+B -0.07 | +0.5 / -0.6 |
| 181 | HIGH-sit | 0.12 / 0.01 / 0.69 | 12.5 / 39 | 0.00 | clear ground directly ahead (cell (5,4)); flat running | med-high | R+A +0.07, R +0.04 | R+A+B -0.06, L+A -0.03 | +0.9 / -0.8 |
| 448 | HIGH-sit | 0.10 / 0.01 / 0.52 | 6.7 / 25 | 0.00 | Mario mid-jump over the first Goomba (A held) | med | L+A+B +0.11, R+A +0.10 | R+B -0.27, noop -0.10 | +0.8 / -1.8 |
| 70 | HIGH-sit | 0.09 / 0.00 / 0.52 | 7.8 / 25 | 0.00 | Mario airborne mid-height (Goomba 1, pipe 1) | med | R+A +0.19, L+A+B +0.11 | R+A+B -0.39, R+B -0.16 | +1.5 / -3.0 |
| 382 | specific | 0.07 / 0.04 / 0.13 | 4.9 / 15 | 0.00 | Mario left of an upcoming pipe; pushes LEFT | med | L+A+B +0.38, L+A +0.30 | R+A+B -0.73, R+B -0.42 | +1.8 / -3.6 |
| 399 | HIGH-sit | 0.04 / 0.00 / 0.24 | 3.9 / 17 | 0.00 | Goomba below/ahead of airborne Mario | low | noop +0.22, R+B +0.18 | R+A -0.62, L+A -0.06 | +0.9 / -2.4 |
| 17 | specific | 0.02 / 0.00 / 0.13 | 8.9 / 20 | 0.00 | level start, Mario left of his usual column | high | up +0.22, L+B +0.22 | R+A+B -0.73, A -0.15 | +2.0 / -6.5 |
| 122 | specific | 0.02 / 0.00 / 0.09 | 8.8 / 36 | 0.00 | first Goomba close ahead on the ground | high | L+A +0.11, L+A+B +0.06 | A -0.07, up -0.07 | +1.0 / -0.7 |
| 159 | specific | 0.00 / 0.00 / 0.02 | 7.2 / 17 | 0.00 | pipe 1 directly ahead (scene-specific) | med-high | R+A +0.24, L+A+B +0.16 | R+A+B -0.51, R+B -0.30 | +1.8 / -3.7 |

Groups: *always-on* = never 0; *LOW* = on in (almost) all stuck rows; *HIGH-fam* = the redundant running family (within HIGH rows 280/102/234/248/162/447 correlate 0.59-0.91 with each other, 267 at 0.20-0.44; over all rows 0.82-0.99); *HIGH-sit* = HIGH-regime units tied to a sub-situation; *specific* = one place or situation.

Full centered W9 columns (W9[a,u] - mean_a W9[a,u]) and the W9 mean (value weight):

| unit | noop | R | R+A | R+B | R+A+B | A | L | L+A | L+B | L+A+B | down | up | mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 148 | -0.02 | +0.00 | +0.00 | +0.02 | +0.24 | -0.03 | -0.04 | -0.04 | -0.03 | -0.06 | -0.02 | -0.02 | +0.04 |
| 432 | +0.01 | -0.04 | -0.13 | -0.09 | -0.38 | +0.07 | +0.12 | +0.09 | +0.10 | +0.17 | +0.06 | +0.03 | -0.26 |
| 137 | -0.01 | +0.00 | -0.03 | +0.15 | +0.52 | -0.06 | -0.09 | -0.12 | -0.10 | -0.14 | -0.06 | -0.07 | +0.19 |
| 244 | -0.03 | +0.04 | +0.00 | +0.16 | +0.28 | -0.07 | -0.06 | -0.09 | -0.06 | -0.11 | -0.03 | -0.03 | +0.15 |
| 486 | -0.02 | -0.02 | +0.11 | +0.11 | +0.07 | -0.03 | +0.00 | -0.05 | -0.03 | -0.13 | -0.00 | -0.01 | +0.05 |
| 267 | -0.01 | -0.00 | -0.11 | +0.06 | +0.03 | -0.00 | +0.01 | +0.02 | +0.00 | +0.03 | -0.01 | -0.02 | +0.14 |
| 280 | +0.04 | +0.01 | -0.05 | +0.02 | -0.01 | -0.02 | +0.01 | -0.03 | -0.01 | +0.02 | -0.01 | +0.04 | +0.19 |
| 102 | +0.02 | +0.02 | +0.04 | +0.09 | -0.06 | -0.00 | -0.02 | -0.04 | -0.00 | -0.04 | +0.04 | -0.04 | +0.19 |
| 234 | +0.03 | +0.02 | -0.02 | +0.01 | +0.10 | -0.00 | -0.02 | -0.03 | -0.04 | -0.03 | -0.01 | +0.00 | +0.19 |
| 248 | -0.01 | -0.01 | -0.02 | +0.02 | +0.01 | -0.04 | +0.01 | +0.02 | +0.02 | -0.03 | +0.04 | -0.00 | +0.20 |
| 162 | -0.01 | -0.02 | +0.02 | -0.08 | -0.07 | +0.00 | +0.02 | -0.04 | +0.04 | +0.11 | -0.03 | +0.04 | +0.22 |
| 447 | +0.09 | +0.03 | +0.08 | -0.06 | -0.53 | +0.08 | +0.07 | +0.05 | +0.03 | +0.06 | +0.04 | +0.06 | -0.24 |
| 307 | +0.03 | +0.04 | -0.13 | +0.18 | -0.03 | -0.05 | -0.00 | -0.09 | +0.04 | -0.11 | +0.06 | +0.05 | +0.47 |
| 273 | -0.04 | +0.03 | +0.04 | +0.02 | +0.17 | -0.01 | -0.02 | -0.01 | -0.03 | -0.10 | -0.02 | -0.04 | +0.17 |
| 258 | +0.01 | -0.02 | +0.02 | -0.07 | +0.07 | +0.02 | -0.05 | -0.08 | -0.02 | +0.07 | +0.02 | +0.03 | -0.33 |
| 181 | -0.02 | +0.04 | +0.07 | +0.03 | -0.06 | -0.01 | +0.00 | -0.03 | +0.01 | -0.02 | -0.00 | -0.00 | +0.46 |
| 448 | -0.10 | -0.02 | +0.10 | -0.27 | +0.02 | +0.01 | +0.02 | +0.09 | +0.10 | +0.11 | -0.01 | -0.05 | +0.72 |
| 70 | +0.04 | -0.01 | +0.19 | -0.16 | -0.39 | +0.04 | +0.05 | +0.01 | +0.01 | +0.11 | +0.04 | +0.06 | +0.27 |
| 382 | +0.02 | -0.03 | -0.07 | -0.42 | -0.73 | +0.11 | +0.17 | +0.30 | +0.17 | +0.38 | +0.05 | +0.05 | -0.60 |
| 399 | +0.22 | -0.01 | -0.62 | +0.18 | +0.13 | +0.08 | +0.09 | -0.06 | +0.01 | -0.01 | -0.03 | +0.02 | +0.03 |
| 17 | +0.20 | +0.07 | +0.16 | +0.06 | -0.73 | -0.15 | +0.10 | -0.13 | +0.22 | -0.01 | -0.00 | +0.22 | -0.86 |
| 122 | -0.01 | -0.00 | -0.07 | +0.00 | +0.00 | -0.07 | +0.05 | +0.11 | -0.04 | +0.06 | +0.02 | -0.07 | -0.60 |
| 159 | +0.01 | -0.04 | +0.24 | -0.30 | -0.51 | +0.14 | +0.03 | +0.12 | +0.09 | +0.16 | +0.02 | +0.04 | -0.44 |

## Cross-unit findings

1. **Two regimes, geometry-driven, not motion-driven.** 98% of LOW rows have a static screen (ground rows unchanged over the 4-picture stack) vs 15% of HIGH rows, but inside each regime scrolling hardly matters: in HIGH rows 267 is 28.8 (static) vs 34.4 (scrolling), 280 22.4 vs 27.8; in LOW rows 432 is 10.8 vs 12.5 and 137 10.5 vs 15.0 (`scroll_out.txt`). What flips the regime is the scene right in front of Mario: the HIGH family is shut off by a pipe lip / obstacle in cells (5,2)-(5,4) and (6,3) (their disc maps; their weak rows are mostly 'pipe directly ahead', a few 'Goomba ahead' or level start).
2. **In the stuck regime this subset pushes FOR R+A+B, not against it.** Mean centered contribution per LOW row: 148 R+A+B +12.8, 137 +5.5, 244 +1.5, 432 -4.1; sum R+A+B +15.7, R+B +2.5, L+A+B -3.5, A -1.6 (centered 9.bias R+A+B is +0.38). Of the units here only 432 (and the stall unit 382) push toward the left. So any net LOW-regime push against R+A+B (lead's note: 349 -1.05, 367 -0.73) has to come from the other LOW units (129, 463, 335, 322, 349, 379, 367), not from 137/244 (which favour R+A+B) or 148.
3. **The running family is mostly a value signal.** 267/280/102/234/248/162/447 add +22.4 on average to every Q in HIGH rows (0.05 in LOW). Their summed centered effect per HIGH row is R+A+B -9.6, R+A -3.0, R+B +3.5, noop +3.3; the R+A+B part comes almost entirely from 447 (-10.2 per active row), the R+A part mostly from 267 (-0.11 x ~33).
4. **Danger/obstacle detectors exist but have weak or misdirected outputs.** 122 (Goomba close ahead) ramps up over the last 3-6 decisions of all 7 first-Goomba deaths (peaks 14-36) but its column barely moves the policy (|col| <= 0.11, flips 18 rows). 432 rises with it (peaks 10-21). 382 (Mario left of a pipe) pushes LEFT (L+A+B +0.38, R+A+B -0.73) and is concentrated in the pipe-2 stalls. 159 (pipe 1 ahead) and 70/448 (airborne) push R+A (jump without B) over R+A+B.
5. **Level start.** 17 makes the net stand still (noop) at x < 100 in 20 of 30 games (79 decisions).

Overview images: `img/top50_mean_frames.png` (mean of each unit's 50 strongest pictures), `img/spatial_maps.png` (per unit: net |w|*meanfeat map, variance-share map, disc map; red +, blue -), `img/xbin_strips.png` (x profile, all rows and non-loop rows, each unit scaled to its own max). Full x-bin table: `xbins_table.txt`.

## Per-unit sections

### Unit 148 - always on; boosted by tall pipe at screen centre (always-on; confidence high / med)
- **Firing:** all 1.000, LOW 1.000, HIGH 1.000, MID 1.000 (13143 rows, 30 games). Active: mean 49.50, median 53.97, max 61.62; mean over all LOW rows 52.84, HIGH 35.10. b7 +0.319, pre-activation mean 49.6 (sd 8.3). corr with Qmax -0.76.
- **x profile (bins of 50, all rows):** top 700-750: 55.4 (n390), 600-650: 54.0 (n7821), 850-900: 52.7 (n209), 800-850: 50.9 (n1899); active x p10/50/90 = [466, 611, 812]. Loop share 0.78, LOW share 0.85 - mostly the stuck loops.
- **Montage** (`img/u148_top.png`, `img/u148_weak.png`): Top (57-62): all at the tall pipes - pipe 3 (e24 x722, e5 x720, e26 x724, e22 x721, e3 x722, e18 x721, e17 x716, e28 x718) and pipe 4 (e20 x861, e9 x903, e2 x899, e21 x863); Mario at/above the pipe base, pipe at screen centre. Weak (29-40): open screens - level start (e26 x40: 28.7), e27 x230, e21 x434, e24 x640.
- **Where it looks:** mass (5,4) 3.4 [+3.0], (5,3) 3.3 [+2.8], (5,2) 3.1 [+3.0] (top-3 = 16% of total mass 62). Disc: (5,4) +3.5, (5,2) +2.4, (5,3) +2.3; most negative (6,5) -0.4, (6,3) -0.4.
- **Detects:** Never off (28.7-61.6): a bias-like unit whose level is raised by a tall pipe at the screen centre-bottom (the stuck screens: x-bins 600-650, 700-750, 800-900 = 51-55; most other bins 28-45).
- **Output:** favours R+A+B +0.24 / R+B +0.02, disfavours L+A+B -0.06 / L -0.04; typical per active row R+A+B +11.99, R+B +0.86, L+A+B -2.99, L -2.15; value shift +2.06. Flips 52% of active policy rows (HIGH 46%, LOW 52%); top (without->with): L+A+B->A 3761, L+A+B->up 847, L+A+B->R+A 313. Largest single R+A+B source here: +12.8 per LOW row, +8.5 per HIGH row (centered 9.bias R+A+B is only +0.38); its LOW flips are near-ties in which it keeps A/up ahead of L+A+B.

### Unit 432 - stuck/blocked scene (tall pipe ahead, Goomba contact) (LOW; confidence high / med)
- **Firing:** all 0.879, LOW 1.000, HIGH 0.304, MID 0.734 (11559 rows, 30 games). Active: mean 10.32, median 11.12, max 24.31; mean over all LOW rows 10.84, HIGH 0.98. b7 -0.064, pre-activation mean 7.6 (sd 8.6). corr with Qmax -0.89.
- **x profile (bins of 50, all rows):** top 600-650: 11.1 (n7821), 850-900: 10.6 (n209), 800-850: 9.8 (n1899), 700-750: 9.5 (n390); active x p10/50/90 = [584, 611, 812]. Loop share 0.88, LOW share 0.96 - mostly the stuck loops.
- **Montage** (`img/u432_top.png`, `img/u432_weak.png`): Top (18-24): Mario on the ground pressed against pipe 3 (e17 x721, e28 x718, e18/e19 x719, e12 x718, e15 x696) or pipe 4 (e24/e20 x888, e21 x893, e5 x894), and touching the first Goomba just before death (e27 x302, e8 x303, Q -5/-6). Weak (2.5-5.6): pipe 2 some distance ahead (x498-536, Q 3-6), open screens (x1, x153, x829).
- **Where it looks:** mass (3,3) 3.2 [-1.6], (5,3) 3.1 [+1.5], (6,3) 2.8 [-1.3] (top-3 = 13% of total mass 70). Disc: (6,3) +2.9, (5,4) +2.0, (2,3) +1.8; most negative (5,6) -0.8, (4,4) -0.5.
- **Detects:** Stuck/blocked scene: Mario low with a tall pipe (or a Goomba) right in front; ~11 everywhere on the pipe-3 loop screen (x715-723: 11.4, loop left edge x605-615: 11.2), so it marks the scene, not the exact contact.
- **Output:** favours L+A+B +0.17 / L +0.12, disfavours R+A+B -0.38 / R+A -0.13; typical per active row L+A+B +1.71, L +1.20, R+A+B -3.92, R+A -1.36; value shift -2.66. Flips 90% of active policy rows (HIGH 11%, LOW 97%); top (without->with): R+A+B->L+A+B 3860, R+A+B->A 3688, R+A->L+A+B 930. Mean per LOW row: R+A+B -4.1, L+A+B +1.8. Peaks 10-21 together with 122 in the last decisions of all 7 first-Goomba deaths.

### Unit 137 - Mario left of a tall pipe (pipe 3/4); pit fall (LOW; confidence med)
- **Firing:** all 0.853, LOW 1.000, HIGH 0.140, MID 0.701 (11205 rows, 30 games). Active: mean 10.35, median 11.28, max 33.91; mean over all LOW rows 10.56, HIGH 0.65. b7 +0.157, pre-activation mean 7.4 (sd 8.0). corr with Qmax -0.79.
- **x profile (bins of 50, all rows):** top 1400-1450: 20.0 (n10), 700-750: 12.1 (n390), 600-650: 11.3 (n7821), 550-600: 9.6 (n389); active x p10/50/90 = [611, 611, 812]. Loop share 0.86, LOW share 0.96 - mostly the stuck loops.
- **Montage** (`img/u137_top.png`, `img/u137_weak.png`): Top (22-34): just left of / at pipe 3 (e26 x695, e28 x721, e24 x722, e2 x704, e4 x722, e15 x696, e18 x709, e22 x722, e12 x718, e5/e3 x722); max 33.9 = e17 x1410 falling into the pit (Q -10). Weak (3.7-6.5): approaching pipe 2 (x504-546), left edge of the pipe-4 loop (e24 x812), e17 x1042.
- **Where it looks:** mass (6,2) 4.4 [-2.2], (6,1) 4.3 [-3.4], (6,3) 3.4 [-1.2] (top-3 = 17% of total mass 73). Disc: (5,2) +2.9, (5,3) +2.8, (6,5) +2.2; most negative (6,2) -0.9, (3,3) -0.6.
- **Detects:** Mario close to the left side of a tall pipe (stuck regime: on in 100% of LOW rows); the bottom-left cells (6,0)-(6,2) carry strong negative input (blue in its weak rows).
- **Output:** favours R+A+B +0.52 / R+B +0.15, disfavours L+A+B -0.14 / L+A -0.12; typical per active row R+A+B +5.41, R+B +1.57, L+A+B -1.48, L+A -1.24; value shift +2.01. Flips 50% of active policy rows (HIGH 8%, LOW 51%); top (without->with): L+A+B->A 3704, L+A+B->up 809, L+A+B->R+A 256. Mean per LOW row: R+A+B +5.5 - it works against the retreat, opposite to 432.

### Unit 244 - tall pipe next to Mario, esp. pipe 4 (weaker 137) (LOW; confidence med-low)
- **Firing:** all 0.831, LOW 0.937, HIGH 0.290, MID 0.818 (10919 rows, 30 games). Active: mean 5.93, median 6.55, max 27.02; mean over all LOW rows 5.53, HIGH 1.62. b7 +0.170, pre-activation mean 3.9 (sd 5.6). corr with Qmax -0.41.
- **x profile (bins of 50, all rows):** top 850-900: 9.2 (n209), 1100-1150: 9.0 (n24), 700-750: 7.6 (n390), 650-700: 7.5 (n218); active x p10/50/90 = [594, 611, 812]. Loop share 0.82, LOW share 0.90 - mostly the stuck loops.
- **Montage** (`img/u244_top.png`, `img/u244_weak.png`): Top (16-27): pipe 4 (e18 x853 with two Goombas, e24 x886, e20 x890, e5 x894, e17 x881, e12 x860, e21 x857, e2 x875 Q118) and pipe 3 (e26 x695, e15 x696, e4 x722, e28 x713), Mario usually airborne beside the pipe. Weak: pipe-4 loop left edge (e24 x812: 0.1), pipe 1/2 approach (x432-627).
- **Where it looks:** mass (6,2) 4.8 [-2.4], (5,4) 4.3 [-0.0], (6,1) 3.3 [-1.5] (top-3 = 18% of total mass 67). Disc: (5,3) +2.0, (5,2) +1.6, (5,5) +1.3; most negative (6,2) -1.1, (1,2) -0.7.
- **Detects:** A tall pipe right of Mario, strongest for pipe 4; also mildly on at the level start (x0-100: ~5.6).
- **Output:** favours R+A+B +0.28 / R+B +0.16, disfavours L+A+B -0.11 / L+A -0.09; typical per active row R+A+B +1.64, R+B +0.98, L+A+B -0.68, L+A -0.54; value shift +0.89. Flips 38% of active policy rows (HIGH 18%, LOW 40%); top (without->with): L+A+B->A 2380, L+A+B->up 827, L+A+B->R+A 163. Mean per LOW row: R+A+B +1.5, R+B +0.9.

### Unit 486 - open-area running/jumping; tiny elsewhere (HIGH-sit; confidence low)
- **Firing:** all 0.522, LOW 0.512, HIGH 0.602, MID 0.428 (6864 rows, 30 games). Active: mean 1.30, median 0.38, max 17.08; mean over all LOW rows 0.21, HIGH 2.89. b7 +0.178, pre-activation mean -0.4 (sd 3.1). corr with Qmax +0.58.
- **x profile (bins of 50, all rows):** top 1450-1500: 11.8 (n5), 1550-1600: 10.5 (n6), 1200-1250: 10.3 (n22), 950-1000: 9.6 (n41); active x p10/50/90 = [368, 611, 812]. Loop share 0.22, LOW share 0.24 - not from the loops.
- **Montage** (`img/u486_top.png`, `img/u486_weak.png`): Top (10-17): high-Q running/jumping in open areas - under the first ?-blocks (e5 x322, e28 x323, e6 x310, e22 x319, e4 x331), just past pipe 4 (e17 x980, e9 x982, e12 x985, e26 x986), e2 x1204, pipe 1 ahead (e25 x417, e18 x424). Weak (~0.0-0.1): the loop screens (x611, x812), e10 x302.
- **Where it looks:** mass (5,3) 3.3 [+1.5], (6,2) 2.6 [+1.4], (4,1) 2.4 [-1.7] (top-3 = 15% of total mass 54). Disc: (4,1) +0.4, (6,4) +0.2, (4,0) +0.2; most negative (6,2) -0.2, (0,0) -0.1.
- **Detects:** Running in the open with no obstacle directly ahead (positive (5,3),(6,2),(6,3) contributions); near-zero (median 0.38 when active) most of the time.
- **Output:** favours R+A +0.11 / R+B +0.11, disfavours L+A+B -0.13 / L+A -0.05; typical per active row R+A +0.14, R+B +0.14, L+A+B -0.17, L+A -0.07; value shift +0.06. Flips 15% of active policy rows (HIGH 10%, LOW 17%); top (without->with): L+A+B->A 365, A->up 285, L+A+B->up 124. Output negligible; its flips are LOW near-ties (median Q margin 0.05).

### Unit 267 - clear path ahead; Mario airborne over open ground (HIGH-fam; confidence high / med)
- **Firing:** all 0.223, LOW 0.044, HIGH 0.993, MID 0.754 (2926 rows, 30 games). Active: mean 27.57, median 31.10, max 63.28; mean over all LOW rows 0.26, HIGH 33.49. b7 +0.403, pre-activation mean 2.6 (sd 14.8). corr with Qmax +0.93.
- **x profile (bins of 50, all rows):** top 1300-1350: 54.5 (n9), 1250-1300: 47.9 (n11), 400-450: 43.9 (n171), 350-400: 43.8 (n118); active x p10/50/90 = [81, 493, 875]. Loop share 0.00, LOW share 0.03 - not from the loops.
- **Montage** (`img/u267_top.png`, `img/u267_weak.png`): Top (50-63): Mario airborne above open ground - e2 x1301, e17 x1311 (brick area), e25 x417, e10 x415, e18 x424, e1 x444, e4 x442 (over pipe 1), e9 x1000, e12 x1008 (just past pipe 4), e23/e22/e26 x392-395. Weak (1.8-7.3): stalled in front of pipe 2 (e6 x523, e2/e10 x495, e12 x557, e22 x526; Q 2-6), pipe lip in cells (5,3)-(5,4).
- **Where it looks:** mass (5,2) 4.8 [-4.2], (5,4) 4.4 [-3.7], (5,3) 4.4 [-3.7] (top-3 = 17% of total mass 79). Disc: (5,2) +4.7, (5,4) +4.1, (5,3) +3.7; most negative (0,3) -0.7, (1,4) -0.5.
- **Detects:** Running regime: nothing (pipe lip / obstacle) at Mario's height just ahead, strongest when Mario is in the air.
- **Output:** favours R+B +0.06 / L+A+B +0.03, disfavours R+A -0.11 / up -0.02; typical per active row R+B +1.53, L+A+B +0.84, R+A -2.89, up -0.46; value shift +3.85. Flips 44% of active policy rows (HIGH 50%, LOW 28%); top (without->with): R+A->R+B 277, R+A->noop 198, R+A->R+A+B 172. Mainly a value unit (+3.9 to all Q).

### Unit 280 - clear path; Mario elevated (first Goomba/bricks) (HIGH-fam; confidence high / med)
- **Firing:** all 0.186, LOW 0.003, HIGH 1.000, MID 0.645 (2448 rows, 30 games). Active: mean 24.48, median 24.70, max 50.69; mean over all LOW rows 0.01, HIGH 26.81. b7 +0.315, pre-activation mean 2.5 (sd 11.6). corr with Qmax +0.95.
- **x profile (bins of 50, all rows):** top 1500-1550: 48.0 (n5), 300-350: 43.2 (n105), 1250-1300: 41.4 (n11), 1550-1600: 41.2 (n6); active x p10/50/90 = [63, 436, 935]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u280_top.png`, `img/u280_weak.png`): Top (47-51): all x304-363, Mario high in the air or on the first brick row above the first Goomba, Q 109-118. Weak (1.3-11): a pipe directly in front (e24 x722, e2 x899, e12 x902, e3 x569, e6 x437, e28 x433).
- **Where it looks:** mass (5,4) 8.9 [-5.6], (5,3) 5.4 [-4.0], (6,3) 5.0 [-2.9] (top-3 = 22% of total mass 88). Disc: (5,4) +6.3, (6,3) +5.1, (5,3) +3.9; most negative (4,3) -2.1, (3,3) -1.1.
- **Detects:** Same as 267 (HIGH family): clear path ahead, maximal with Mario elevated.
- **Output:** favours up +0.04 / noop +0.04, disfavours R+A -0.05 / L+A -0.03; typical per active row up +1.05, noop +0.91, R+A -1.32, L+A -0.83; value shift +4.65. Flips 27% of active policy rows (HIGH 29%, LOW 7%); top (without->with): R+A->noop 89, L+B->noop 73, R+A+B->R+B 72. Centered column tiny (|col| <= 0.05); mainly a value unit.

### Unit 102 - clear path; Mario airborne (HIGH-fam; confidence high / med)
- **Firing:** all 0.181, LOW 0.003, HIGH 0.996, MID 0.549 (2384 rows, 30 games). Active: mean 27.03, median 27.45, max 51.50; mean over all LOW rows 0.02, HIGH 28.79. b7 +0.301, pre-activation mean 1.5 (sd 12.9). corr with Qmax +0.94.
- **x profile (bins of 50, all rows):** top 1500-1550: 47.8 (n5), 1200-1250: 42.6 (n22), 1250-1300: 42.6 (n11), 300-350: 42.6 (n105); active x p10/50/90 = [60, 438, 944]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u102_top.png`, `img/u102_weak.png`): Top (48-52): airborne x185-344 (e20 x185, e23 x255, e15 x256, e12 x269, e28 x335, e4 x331, e26 x339, e10 x338, e13 x344) and on the brick platforms x1238-1244 (e2, e17, e9). Weak (1-8.4): pipe directly ahead (x704, 717, 726, 898, 523) or pipe 1 under Mario (x432).
- **Where it looks:** mass (5,4) 9.3 [-6.4], (5,3) 5.4 [-3.3], (6,3) 4.6 [-2.6] (top-3 = 21% of total mass 92). Disc: (5,4) +7.3, (6,3) +4.7, (5,2) +3.5; most negative (3,3) -1.2, (0,4) -0.8.
- **Detects:** HIGH family: clear path ahead, Mario airborne.
- **Output:** favours R+B +0.09 / R+A +0.04, disfavours R+A+B -0.06 / up -0.04; typical per active row R+B +2.38, R+A +1.07, R+A+B -1.55, up -1.17; value shift +5.03. Flips 48% of active policy rows (HIGH 50%, LOW 21%); top (without->with): up->R+B 280, R+A+B->R+B 246, up->noop 229. Mainly a value unit; small R+B preference.

### Unit 234 - clear path; Mario airborne over open ground (HIGH-fam; confidence high / med)
- **Firing:** all 0.180, LOW 0.006, HIGH 0.994, MID 0.453 (2366 rows, 30 games). Active: mean 22.19, median 22.26, max 46.78; mean over all LOW rows 0.01, HIGH 24.47. b7 +0.364, pre-activation mean 1.3 (sd 11.2). corr with Qmax +0.95.
- **x profile (bins of 50, all rows):** top 1500-1550: 44.0 (n5), 1600-1650: 37.7 (n4), 1250-1300: 35.8 (n11), 300-350: 35.5 (n105); active x p10/50/90 = [60, 437, 938]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u234_top.png`, `img/u234_weak.png`): Top (43-47): airborne over open ground - e6/e11/e1/e20/e7 x172-180, e19/e24/e26/e13 x344-363, e17 x1243, e9 x1238, e2 x1522; strong positive bottom row (empty ground under Mario). Weak: pipe ahead (x722, 689, 687, 570, 514).
- **Where it looks:** mass (5,4) 6.9 [-5.2], (5,3) 6.4 [-3.9], (6,3) 5.3 [-2.8] (top-3 = 20% of total mass 91). Disc: (5,4) +5.8, (6,3) +4.6, (5,3) +3.8; most negative (3,3) -1.1, (0,6) -0.8.
- **Detects:** HIGH family: open ground below/ahead, Mario airborne.
- **Output:** favours R+A+B +0.10 / noop +0.03, disfavours L+B -0.04 / L+A+B -0.03; typical per active row R+A+B +2.16, noop +0.56, L+B -0.92, L+A+B -0.67; value shift +4.22. Flips 33% of active policy rows (HIGH 36%, LOW 2%); top (without->with): L+B->noop 161, R+B->R+A+B 139, L+B->R+B 77. The only family member that favours R+A+B.

### Unit 248 - clear path; Mario on/above first brick row (HIGH-fam; confidence high / med)
- **Firing:** all 0.178, LOW 0.003, HIGH 0.992, MID 0.472 (2334 rows, 30 games). Active: mean 20.20, median 20.58, max 52.25; mean over all LOW rows 0.01, HIGH 22.04. b7 +0.322, pre-activation mean 1.2 (sd 10.1). corr with Qmax +0.93.
- **x profile (bins of 50, all rows):** top 1500-1550: 40.0 (n5), 1600-1650: 36.6 (n4), 300-350: 35.5 (n105), 350-400: 35.1 (n118); active x p10/50/90 = [58, 424, 944]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u248_top.png`, `img/u248_weak.png`): Top (44-52): x334-353 only (e13, e2, e19, e4, e26, e24, e20, e28, e10, e6, e21, e18): Mario on or above the first brick row, Goomba below, mostly R+B/noop chosen. Weak: pipe ahead (x552, 563, 659, 898), Goomba near (e0 x279).
- **Where it looks:** mass (5,4) 6.4 [-4.2], (5,3) 6.0 [-3.5], (6,3) 5.5 [-2.8] (top-3 = 20% of total mass 90). Disc: (6,3) +5.4, (5,4) +5.1, (5,3) +3.2; most negative (4,3) -1.2, (3,3) -1.1.
- **Detects:** HIGH family; peak scene = Mario elevated over the first Goomba.
- **Output:** favours down +0.04 / L+B +0.02, disfavours A -0.04 / L+A+B -0.03; typical per active row down +0.73, L+B +0.43, A -0.91, L+A+B -0.56; value shift +4.04. Flips 22% of active policy rows (HIGH 24%, LOW 7%); top (without->with): A->noop 96, A->L+A 89, A->R+B 81. Centered column negligible (|col| <= 0.04); value unit.

### Unit 162 - clear path; Mario on/above bricks (HIGH-fam; confidence high / med)
- **Firing:** all 0.174, LOW 0.001, HIGH 0.988, MID 0.437 (2291 rows, 30 games). Active: mean 12.19, median 10.69, max 33.56; mean over all LOW rows 0.00, HIGH 12.97. b7 +0.190, pre-activation mean -0.6 (sd 7.1). corr with Qmax +0.88.
- **x profile (bins of 50, all rows):** top 1500-1550: 26.7 (n5), 300-350: 26.2 (n105), 1200-1250: 26.0 (n22), 1550-1600: 23.4 (n6); active x p10/50/90 = [57, 417, 933]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u162_top.png`, `img/u162_weak.png`): Top (30-34): x312-375 on/above the first bricks (e9, e26, e19, e10, e22, e1, e24, e21, e13, e25) and e2/e17 x1243-1244. Weak: pipe ahead (x432-434, 717), level start (e2 x1), e17 x1056, e9 x249.
- **Where it looks:** mass (5,4) 6.4 [-3.0], (6,3) 4.8 [-2.8], (5,3) 4.7 [-2.2] (top-3 = 22% of total mass 74). Disc: (6,3) +4.8, (5,4) +3.3, (5,5) +2.0; most negative (4,3) -1.6, (4,4) -1.2.
- **Detects:** HIGH family; peaks with Mario elevated on block rows.
- **Output:** favours L+A+B +0.11 / L+B +0.04, disfavours R+B -0.08 / R+A+B -0.07; typical per active row L+A+B +1.34, L+B +0.54, R+B -0.93, R+A+B -0.89; value shift +2.65. Flips 15% of active policy rows (HIGH 16%, LOW 23%); top (without->with): R+B->noop 97, R+A+B->noop 29, L+A->noop 22. Slight L+A+B preference; small.

### Unit 447 - clear path; Mario on/above first bricks; R+A+B brake (HIGH-fam; confidence high / med)
- **Firing:** all 0.167, LOW 0.000, HIGH 0.972, MID 0.348 (2199 rows, 30 games). Active: mean 19.35, median 17.19, max 55.75; mean over all LOW rows 0.00, HIGH 19.45. b7 -0.146, pre-activation mean -10.0 (sd 14.7). corr with Qmax +0.87.
- **x profile (bins of 50, all rows):** top 300-350: 41.1 (n105), 1500-1550: 39.0 (n5), 1600-1650: 35.4 (n4), 350-400: 34.0 (n118); active x p10/50/90 = [55, 402, 952]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u447_top.png`, `img/u447_weak.png`): Top (46-56): x303-375 (e13 x344, e2 x346, e19 x349, e4 x343, e24 x353, e26 x339, e15 x304, e23 x303, e28 x335, e20 x341, e9 x375, e18 x303): Mario on/above the first brick row. Weak (1.8-10): Mario low near the hill or a pipe (e26 x78, e15 x77, e28 x507, e20 x564, e17 x853, e23 x428).
- **Where it looks:** mass (5,3) 9.1 [-7.2], (6,3) 7.7 [-4.1], (5,4) 7.3 [-4.0] (top-3 = 22% of total mass 107). Disc: (6,3) +7.3, (5,3) +7.1, (5,2) +5.5; most negative (4,3) -1.6, (0,4) -1.4.
- **Detects:** HIGH family (most selective: 0% of LOW rows); clear path / Mario elevated.
- **Output:** favours noop +0.09 / A +0.08, disfavours R+A+B -0.53 / R+B -0.06; typical per active row noop +1.74, A +1.61, R+A+B -10.17, R+B -1.15; value shift -4.56. Flips 57% of active policy rows (HIGH 58%, LOW 40%); top (without->with): R+A+B->R+B 462, R+A+B->noop 243, R+A+B->R+A 148. Main R+A+B brake of the running regime: mean dQ(R+A+B - R+B) = -9.4 over its active HIGH rows; inside HIGH it changes 1104 of 1901 active policy decisions (R+A+B->R+B 452, ->noop 217, ->R+A 144, ->L+A 127).

### Unit 307 - Mario airborne before/over pipe 1 (also pipe 4) (HIGH-sit; confidence low-med)
- **Firing:** all 0.157, LOW 0.089, HIGH 0.434, MID 0.414 (2062 rows, 29 games). Active: mean 4.38, median 3.53, max 21.25; mean over all LOW rows 0.17, HIGH 2.97. b7 +0.174, pre-activation mean -3.4 (sd 6.8). corr with Qmax +0.46.
- **x profile (bins of 50, all rows):** top 900-950: 11.1 (n30), 950-1000: 8.8 (n41), 400-450: 8.5 (n171), 0-50: 7.3 (n205); active x p10/50/90 = [51, 539, 837]. Loop share 0.03, LOW share 0.19 - not from the loops.
- **Montage** (`img/u307_top.png`, `img/u307_weak.png`): Top (16-21): 11 of 12 are Mario airborne approaching/over pipe 1 (x424-444: e17, e1, e21, e3, e4, e5, e9, e6, e18, e13, e20) plus e2 x923 over pipe 4; ?-block at the upper left adds positive input. Weak (0.0-0.5): pipe at the right screen edge (x370-378), loop x815, open x143-158.
- **Where it looks:** mass (4,6) 5.8 [-3.7], (5,4) 5.5 [+1.1], (5,3) 3.4 [-2.4] (top-3 = 18% of total mass 83). Disc: (4,6) +3.9, (0,2) +1.7, (5,6) +1.2; most negative (3,3) -0.9, (5,4) -0.8.
- **Detects:** Mario jumping toward a short pipe at screen centre while the right screen edge (cells (3..5,6)) is empty; also level-start rows (x0-100 mean ~7).
- **Output:** favours R+B +0.18 / down +0.06, disfavours R+A -0.13 / L+A+B -0.11; typical per active row R+B +0.78, down +0.26, R+A -0.55, L+A+B -0.46; value shift +2.05. Flips 22% of active policy rows (HIGH 20%, LOW 23%); top (without->with): noop->R+B 72, R+A+B->R+B 43, L+A+B->A 34. Small effects.

### Unit 273 - Mario elevated near block rows (HIGH-sit; confidence med-low)
- **Firing:** all 0.139, LOW 0.036, HIGH 0.563, MID 0.501 (1821 rows, 30 games). Active: mean 7.05, median 3.96, max 48.03; mean over all LOW rows 0.10, HIGH 5.20. b7 +0.169, pre-activation mean -12.2 (sd 9.8). corr with Qmax +0.54.
- **x profile (bins of 50, all rows):** top 1300-1350: 23.3 (n9), 300-350: 23.3 (n105), 1350-1400: 21.8 (n9), 1200-1250: 19.2 (n22); active x p10/50/90 = [43, 493, 699]. Loop share 0.00, LOW share 0.09 - not from the loops.
- **Montage** (`img/u273_top.png`, `img/u273_weak.png`): Top (32-48): x318-346 Mario elevated near the first ?-block/brick row (e5, e28, e4, e20, e6, e13, e2, e3, e19, e26, e22) and e12 x1226 on bricks. Weak (0-2.0): pipe 2/3 ahead (x493-518, x668), loop (e5 x818), level start (x57).
- **Where it looks:** mass (5,2) 4.3 [-3.6], (5,3) 3.3 [-0.4], (5,4) 3.2 [-2.2] (top-3 = 15% of total mass 73). Disc: (5,2) +3.7, (0,3) +2.1, (0,4) +1.9; most negative (4,3) -1.5, (5,5) -1.0.
- **Detects:** Mario elevated in the block-row areas (x-bins 300-450: 10-23, 1200-1500: 14-23).
- **Output:** favours R+A+B +0.17 / R+A +0.04, disfavours L+A+B -0.10 / up -0.04; typical per active row R+A+B +1.18, R+A +0.31, L+A+B -0.72, up -0.30; value shift +1.17. Flips 22% of active policy rows (HIGH 17%, LOW 50%); top (without->with): L+A+B->L+A 53, A->R+A+B 45, noop->R+B 40. Small effects.

### Unit 258 - Mario mid-jump at left-centre, ground below empty (HIGH-sit; confidence med-low)
- **Firing:** all 0.133, LOW 0.000, HIGH 0.769, MID 0.305 (1754 rows, 30 games). Active: mean 7.24, median 6.27, max 26.31; mean over all LOW rows 0.00, HIGH 5.79. b7 -0.150, pre-activation mean -14.6 (sd 11.3). corr with Qmax +0.72.
- **x profile (bins of 50, all rows):** top 1600-1650: 14.3 (n4), 250-300: 13.1 (n130), 300-350: 12.3 (n105), 150-200: 12.1 (n130); active x p10/50/90 = [43, 348, 850]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u258_top.png`, `img/u258_weak.png`): Top (23-26): x303-314, Mario rising over the first Goomba (Goomba below-right), R+A chosen in 11 of 12. Weak (0.3-2.2): pipe ahead (x479, 660), on the brick row (e2 x1325), level start.
- **Where it looks:** mass (5,3) 8.0 [-7.6], (6,2) 6.5 [-0.0], (6,6) 4.7 [-2.0] (top-3 = 20% of total mass 95). Disc: (5,3) +7.0, (6,6) +2.7, (6,4) +2.7; most negative (4,3) -2.8, (4,4) -1.2.
- **Detects:** Mario mid-jump (rising) left of centre with empty ground under him; x-bins 150-350 strongest.
- **Output:** favours R+A+B +0.07 / L+A+B +0.07, disfavours L+A -0.08 / R+B -0.07; typical per active row R+A+B +0.51, L+A+B +0.48, L+A -0.60, R+B -0.51; value shift -2.36. Flips 17% of active policy rows (HIGH 18%, LOW 0%); top (without->with): R+B->R+A+B 84, L+A->noop 56, R+B->noop 40. Tiny; its W9 mean (-0.33) lowers all Q.

### Unit 181 - clear ground directly ahead (cell (5,4)); flat running (HIGH-sit; confidence med-high)
- **Firing:** all 0.123, LOW 0.005, HIGH 0.690, MID 0.248 (1612 rows, 30 games). Active: mean 12.54, median 12.38, max 39.19; mean over all LOW rows 0.02, HIGH 9.22. b7 +0.169, pre-activation mean -15.7 (sd 11.7). corr with Qmax +0.70.
- **x profile (bins of 50, all rows):** top 200-250: 25.2 (n126), 1150-1200: 23.0 (n17), 1400-1450: 21.3 (n10), 1100-1150: 20.6 (n24); active x p10/50/90 = [40, 271, 1019]. Loop share 0.00, LOW share 0.01 - not from the loops.
- **Montage** (`img/u181_top.png`, `img/u181_weak.png`): Top (36-39): x233-246 (e3, e12, e4, e7, e24, e25, e14, e21, e6, e28, e26, e5), Mario running on flat ground (R+B) with the first Goomba still at the right edge. Weak (0.2-4.7): pipe 2 ahead (x558-566), pipe 1 ahead (x399), Goomba near (x313), bricks (x1218).
- **Where it looks:** mass (5,4) 11.6 [-10.7], (5,3) 5.9 [-3.3], (4,3) 4.1 [-3.1] (top-3 = 24% of total mass 89). Disc: (5,4) +11.3, (5,3) +4.1, (4,3) +3.5; most negative (0,2) -1.0, (6,2) -0.9.
- **Detects:** Nothing at ground level directly ahead of Mario (strong negative weights at (5,4) explain 32% of its variance).
- **Output:** favours R+A +0.07 / R +0.04, disfavours R+A+B -0.06 / L+A -0.03; typical per active row R+A +0.91, R +0.44, R+A+B -0.75, L+A -0.41; value shift +5.72. Flips 18% of active policy rows (HIGH 19%, LOW 2%); top (without->with): R+A+B->R+B 98, noop->R+B 85, R+A+B->R+A 21. Small; W9 mean +0.46 (value +5.7).

### Unit 448 - Mario mid-jump over the first Goomba (A held) (HIGH-sit; confidence med)
- **Firing:** all 0.101, LOW 0.011, HIGH 0.522, MID 0.255 (1331 rows, 30 games). Active: mean 6.66, median 5.80, max 25.39; mean over all LOW rows 0.03, HIGH 3.96. b7 +0.138, pre-activation mean -4.0 (sd 6.6). corr with Qmax +0.59.
- **x profile (bins of 50, all rows):** top 250-300: 9.5 (n130), 300-350: 8.0 (n105), 50-100: 6.9 (n145), 900-950: 6.7 (n30); active x p10/50/90 = [34, 310, 818]. Loop share 0.00, LOW share 0.03 - not from the loops.
- **Montage** (`img/u448_top.png`, `img/u448_weak.png`): Top (21-25): x301-314 (e23, e19, e25, e15, e26, e14, e18, e10, e24, e13, e21, e2), Mario mid-air over the first Goomba with R+A held. Weak (0-2): level start, loop (e3 x612), pipe 2/4 screens.
- **Where it looks:** mass (5,3) 5.0 [-3.1], (5,2) 4.9 [-1.8], (6,3) 4.7 [-1.6] (top-3 = 17% of total mass 87). Disc: (6,3) +3.1, (5,3) +2.5, (5,2) +2.0; most negative (4,4) -2.8, (4,5) -1.5.
- **Detects:** Mario in the air at left-centre height (cells (3,2)-(4,3)) with the Goomba below.
- **Output:** favours L+A+B +0.11 / R+A +0.10, disfavours R+B -0.27 / noop -0.10; typical per active row L+A+B +0.76, R+A +0.68, R+B -1.77, noop -0.64; value shift +4.78. Flips 21% of active policy rows (HIGH 17%, LOW 74%); top (without->with): R+B->noop 50, A->L+A+B 45, A->R+A 29. Mainly disfavours R+B (and noop) while Mario is mid-jump; R+A, L+A+B, L+B, L+A gain about equally. Its W9 mean (+0.72) is the largest in this set.

### Unit 70 - Mario airborne mid-height (Goomba 1, pipe 1) (HIGH-sit; confidence med)
- **Firing:** all 0.093, LOW 0.000, HIGH 0.525, MID 0.260 (1226 rows, 30 games). Active: mean 7.80, median 5.85, max 25.09; mean over all LOW rows 0.00, HIGH 4.17. b7 +0.111, pre-activation mean -15.3 (sd 8.7). corr with Qmax +0.56.
- **x profile (bins of 50, all rows):** top 1300-1350: 19.8 (n9), 1000-1050: 13.1 (n30), 1650-1700: 12.7 (n8), 250-300: 12.2 (n130); active x p10/50/90 = [33, 377, 853]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u070_top.png`, `img/u070_weak.png`): Top (21-25): over the first Goomba (e6 x310, e5 x322, e9 x297, e14 x295, e21 x299, e3 x306, e18 x291; R+A), over pipe 1 (e23 x440, e4 x442, e1 x444), e17 x1335, e2 x1686. Weak (0.1-3): open/level start, Mario low.
- **Where it looks:** mass (5,2) 8.1 [-7.5], (5,3) 6.0 [-1.0], (5,4) 5.1 [-2.8] (top-3 = 22% of total mass 87). Disc: (5,2) +8.1, (5,4) +2.4, (0,4) +2.2; most negative (4,5) -0.8, (4,3) -0.7.
- **Detects:** Mario airborne at mid height while jumping an obstacle.
- **Output:** favours R+A +0.19 / L+A+B +0.11, disfavours R+A+B -0.39 / R+B -0.16; typical per active row R+A +1.45, L+A+B +0.89, R+A+B -3.00, R+B -1.22; value shift +2.10. Flips 22% of active policy rows (HIGH 22%, LOW 0%); top (without->with): R+A+B->R+B 51, R+B->noop 48, R+A+B->R+A 43. Prefers jumping without B: R+A beats R+A+B by 4.5 per active row.

### Unit 382 - Mario left of an upcoming pipe; pushes LEFT (specific; confidence med)
- **Firing:** all 0.070, LOW 0.041, HIGH 0.125, MID 0.401 (914 rows, 29 games). Active: mean 4.89, median 4.90, max 15.38; mean over all LOW rows 0.26, HIGH 0.32. b7 -0.038, pre-activation mean -20.8 (sd 9.8). corr with Qmax +0.02.
- **x profile (bins of 50, all rows):** top 500-550: 4.6 (n362), 450-500: 3.9 (n251), 0-50: 2.2 (n205), 550-600: 2.1 (n389); active x p10/50/90 = [27, 506, 592]. Loop share 0.00, LOW share 0.62 - mostly non-loop stalls.
- **Montage** (`img/u382_top.png`, `img/u382_weak.png`): Top (8.5-15): Mario (mostly airborne) a short distance left of a pipe - pipe 2 (e12 x559, e6 x548, e2 x542, e10 x518), pipe 1 (e28 x435, e14 x415, e3 x414, e23 x434), pipe 4 (e24 x849, e20 x865, e9 x834, e21 x857); Q 2-60. Weak: level start (x1-29), x420, 521, 711.
- **Where it looks:** mass (4,3) 7.5 [-3.2], (3,3) 6.3 [-5.8], (5,3) 6.3 [-2.7] (top-3 = 19% of total mass 103). Disc: (4,3) +3.7, (3,3) +3.6, (4,4) +3.3; most negative (4,1) -1.4, (3,4) -1.3.
- **Detects:** Mario left of a pipe that blocks the way (mostly pipe 2), low/medium value.
- **Output:** favours L+A+B +0.38 / L+A +0.30, disfavours R+A+B -0.73 / R+B -0.42; typical per active row L+A+B +1.84, L+A +1.49, R+A+B -3.57, R+B -2.04; value shift -2.94. Flips 51% of active policy rows (HIGH 29%, LOW 68%); top (without->with): R+A+B->A 102, R+B->noop 71, R+A+B->L+B 64. Retreat driver. 77% of its mass is at x450-600 and 62% in LOW rows: the non-loop pipe-2 stalls of games 2, 6, 10, 12, 22, 26 (their LOW rows sit at x450-600; 382 is on in 46-97% of them). Turns a non-left choice into a left one in 218 of 858 active policy rows, never the reverse.

### Unit 399 - Goomba below/ahead of airborne Mario (HIGH-sit; confidence low)
- **Firing:** all 0.039, LOW 0.000, HIGH 0.237, MID 0.037 (510 rows, 30 games). Active: mean 3.92, median 3.21, max 16.88; mean over all LOW rows 0.00, HIGH 0.94. b7 +0.007, pre-activation mean -16.7 (sd 6.2). corr with Qmax +0.38.
- **x profile (bins of 50, all rows):** top 1200-1250: 10.0 (n22), 1550-1600: 6.6 (n6), 1150-1200: 5.0 (n17), 250-300: 3.3 (n130); active x p10/50/90 = [225, 315, 1180]. Loop share 0.00, LOW share 0.01 - not from the loops.
- **Montage** (`img/u399_top.png`, `img/u399_weak.png`): Top (10-17): e9 x1214, e2 x1216, e12 x1210, e17 x1207 (Goombas on the floating brick platform, Mario jumping), x298-315 (first Goomba below), e13 x236, e11 x246. Weak (0.4-1.2): mixed open scenes.
- **Where it looks:** mass (5,3) 4.6 [-3.6], (5,4) 4.0 [-0.9], (5,2) 2.5 [+1.5] (top-3 = 20% of total mass 55). Disc: (5,3) +4.0, (6,6) +1.9, (5,4) +1.4; most negative (5,2) -1.2, (0,4) -1.0.
- **Detects:** Goomba(s) below/ahead while Mario is in the air (evidence thin: 510 active rows, mean 3.9).
- **Output:** favours noop +0.22 / R+B +0.18, disfavours R+A -0.62 / L+A -0.06; typical per active row noop +0.85, R+B +0.72, R+A -2.43, L+A -0.23; value shift +0.11. Flips 16% of active policy rows (HIGH 16%, LOW 0%); top (without->with): R+A->noop 45, R+A->R+A+B 6, R+A->R+B 6. Evidence thin.

### Unit 17 - level start, Mario left of his usual column (specific; confidence high)
- **Firing:** all 0.023, LOW 0.000, HIGH 0.129, MID 0.066 (302 rows, 29 games). Active: mean 8.92, median 9.27, max 19.78; mean over all LOW rows 0.00, HIGH 1.04. b7 -0.058, pre-activation mean -51.8 (sd 15.7). corr with Qmax +0.21.
- **x profile (bins of 50, all rows):** top 0-50: 10.9 (n205), 50-100: 2.7 (n145), 1700-1750: 0.5 (n6), 100-150: 0.4 (n143); active x p10/50/90 = [2, 37, 92]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u017_top.png`, `img/u017_weak.png`): Top (14-16): the level-start screen with Mario at x2-32 near the left edge (hill at left), Q 44-50, actions noop/R+B (e2 x30, e5 x29, e25 x25, e26 x2, e22 x26, e17 x32, e21 x27). Weak (1.5-3.7): same screen with Mario at x46-106.
- **Where it looks:** mass (5,2) 19.6 [-15.8], (6,2) 12.9 [-2.3], (4,2) 11.3 [-4.9] (top-3 = 27% of total mass 161). Disc: (5,2) +16.2, (6,1) +6.6, (4,2) +5.4; most negative (5,1) -2.2, (5,4) -2.0.
- **Detects:** Start screen with Mario left of the usual screen column (x < ~100); 98% of its mass is at x < 100.
- **Output:** favours up +0.22 / L+B +0.22, disfavours R+A+B -0.73 / A -0.15; typical per active row up +1.98, L+B +1.97, R+A+B -6.48, A -1.35; value shift -7.65. Flips 31% of active policy rows (HIGH 28%, LOW 0%); top (without->with): R+B->noop 73, R+A+B->R+B 10, down->noop 2. Causes standing still at the start: 79 noop decisions in 20 games (ep 2: 16, ep 26: 15); on those rows the median Q[noop]-Q[R+B] is +0.91 with 17 and -0.84 without its term. W9 mean -0.86 (most negative here).

### Unit 122 - first Goomba close ahead on the ground (specific; confidence high)
- **Firing:** all 0.016, LOW 0.000, HIGH 0.089, MID 0.039 (206 rows, 30 games). Active: mean 8.82, median 7.06, max 35.88; mean over all LOW rows 0.00, HIGH 0.61. b7 -0.061, pre-activation mean -29.0 (sd 8.3). corr with Qmax +0.16.
- **x profile (bins of 50, all rows):** top 250-300: 8.5 (n130), 750-800: 6.7 (n67), 1500-1550: 5.6 (n5), 1450-1500: 1.6 (n5); active x p10/50/90 = [266, 296, 803]. Loop share 0.00, LOW share 0.02 - not from the loops.
- **Montage** (`img/u122_top.png`, `img/u122_weak.png`): Top (14-36): the first Goomba right in front of grounded Mario at x269-294 - e7 x288 (35.9, Q17), e0 x286, e27 x291, e8 x292, e16 x283, e11 x294 (all first-Goomba deaths) - plus e14/e25/e10/e12 x269-290 airborne (Q 103-114) and Goombas between pipes 3-4 (e18 x761, e17 x776). Weak (0.4-2.7): Goomba still further right (x257-299).
- **Where it looks:** mass (5,3) 10.1 [-6.5], (5,4) 6.9 [-6.0], (5,2) 5.7 [-0.6] (top-3 = 19% of total mass 117). Disc: (5,3) +5.8, (5,4) +5.6, (2,6) +3.1; most negative (6,3) -1.4, (6,4) -0.7.
- **Detects:** Goomba close ahead at ground level. In all 7 first-Goomba deaths it ramps up over the last 3-6 decisions (peaks 14-36); in 6 of them Qmax collapses from ~90 to between -5.5 and 18.5 at the end (ep 29 died with Qmax ~94). At x260-305 it is active in all rows of the 7 dying games (mean 19.2 when active) and in 82% of rows of the 23 games that passed (mean 7.4, Mario usually above the Goomba).
- **Output:** favours L+A +0.11 / L+A+B +0.06, disfavours A -0.07 / up -0.07; typical per active row L+A +0.97, L+A+B +0.57, A -0.65, up -0.58; value shift -5.28. Flips 9% of active policy rows (HIGH 8%, LOW 0%); top (without->with): R+A+B->L+A 5, up->L+A 4, R+A->L+A 3. It does not promote a jump (flips only 18 rows).

### Unit 159 - pipe 1 directly ahead (scene-specific) (specific; confidence med-high)
- **Firing:** all 0.004, LOW 0.000, HIGH 0.016, MID 0.036 (52 rows, 12 games). Active: mean 7.23, median 7.15, max 17.33; mean over all LOW rows 0.00, HIGH 0.08. b7 -0.006, pre-activation mean -25.7 (sd 6.2). corr with Qmax +0.05.
- **x profile (bins of 50, all rows):** top 400-450: 2.1 (n171), 1600-1650: 1.2 (n4), 350-400: 0.0 (n118), 100-150: 0.0 (n143); active x p10/50/90 = [406, 422, 434]. Loop share 0.00, LOW share 0.00 - not from the loops.
- **Montage** (`img/u159_top.png`, `img/u159_weak.png`): Top (7-17): x406-435 only (e5 x416, e28 x429, e14 x415, e6 x430, e3 x414, e21 x431, e23 x435, e12 x406, e18 x424, e5 x424, e14 x408) + e2 x1646; brick row/?-block at the left of the screen. Weak: same place (x402-434).
- **Where it looks:** mass (5,2) 7.4 [-1.8], (6,2) 4.9 [-3.5], (5,3) 4.9 [+2.6] (top-3 = 16% of total mass 105). Disc: (4,2) +3.1, (2,1) +2.9, (2,0) +2.6; most negative (5,4) -3.9, (5,3) -2.0.
- **Detects:** Pipe 1 directly ahead of Mario (50 of 52 active rows at x400-450).
- **Output:** favours R+A +0.24 / L+A+B +0.16, disfavours R+A+B -0.51 / R+B -0.30; typical per active row R+A +1.77, L+A+B +1.18, R+A+B -3.72, R+B -2.15; value shift -3.20. Flips 35% of active policy rows (HIGH 34%, LOW 0%); top (without->with): R+A+B->L+B 4, R+A+B->R+B 4, R+B->L+A+B 2. Only 52 rows (flips 18).

## Caveats
- Descriptions come from looking at 12 top + 6 weak pictures per unit (newest picture only; the net also sees 3 older pictures) plus the statistics; Mario's height was judged by eye (no reliable automatic Mario detector in grayscale - Goombas and bricks share his gray values).
- The 30 baseline games are strongly correlated (same level, same failure points); x bins beyond ~1000 have few rows (e.g. 1450-1500: 5 rows), so high bin means there are anecdotal.
- 'Flips' is an attribution statistic on recorded rows (Q minus this unit's term), not a prediction of what an edit would do in play (states would change).
