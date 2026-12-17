# Unit atlas B: 22 hidden units of Linear 7 (baseline trace, call 000)

Analyst unit-atlas-B. Recorded data only (trace.npz, cached conv features, base.npz); no game play, no fitting. Scripts: `analyze.py` (rates, x bins, spatial maps, montages), `analyze2.py` (jump age, pipe distance, speed, modulation, zoom montages), `scroll_split.py`, `situations.py`, `goomba_check.py`, `build_atlas.py` (this file). Raw numbers: `stats.txt`, `stats2.txt`, `xbins.txt`, `xmatrix.txt`, `situations.txt`, `montage_legend.txt`.

**Definitions.** LOW = Qmax <= 5 (10526 rows), HIGH = Qmax > 50 (2056 rows), MID = rest (561). *Stuck* = rows of the 5 time-limit episodes after they first came within 10 px of their final max x (9450 rows; the retreat loops at x~611 (eps 3, 4, 15, 28) and x~812 (ep 24)). *Speed* v = (x(i)-x(i-3))/3 px per decision. *Jump age* = decisions since the last A onset (A pressed after a decision without A) - a proxy for being airborne, not a measurement. *Pipe distance* = blocking x of the next pipe ahead (434, 594, 722, 898) minus x. *Scroll split*: the screen scrolls when the ground rows 74-83 change (starts at x~76-93).

**Where it looks.** Feature grid cell (r,c) has a 36x36-px receptive field centred at picture pixel (8r+18, 8c+18). Row 6 = ground band (picture rows 48-84, ground surface at ~72), rows 5-6 cols 2-3 = Mario's usual spot while scrolling (picture col 33-40); the ?-block row (4 blocks up) is around cell row 3-4, the high ?-block / upper brick row around row 0-1; pipe 3/4 tops at cell row 4-5. *mass cells* = top cells of sum_ch |w|*mean feature over the unit's active rows, with the signed sum w*feature after it. *on-drivers* = cells with the largest sum_ch w*(mean f | active - mean f | inactive), i.e. what switches the unit on.

**Output.** Centered W9 column = W9[:,u] - mean over actions (only differences matter); in brackets: column value times the mean activation when active. *Value* = column mean (shifts every Q equally). Images: `img/u<N>.png` (12 top rows green, 6 weak rows blue, prototype row: mean of top 60 rows, ON-OFF picture, S map, D map, motion) and `img/u<N>_zoom.png` (8 top, 4 weak, up to 4 red-header rows of the unit's main regime where it is OFF; 3x, rows 20-84); `img/u<N>_mod.png` = mean picture of the top vs bottom quartile of its active rows and the cell map of what separates them. Tile headers: E episode, P position in episode, X x, H activation, Q Qmax, action (* = random), AGE jump age, V speed. Boxes: red / orange / yellow = 1st-3rd largest positive per-row contribution cell, cyan = most negative.

## Summary table

| unit | group | fires all / LOW / HIGH | act mean (max) | stuck mass | detects (short) | conf | favours | disfavours | value |
|---|---|---|---|---|---|---|---|---|---|
| 446 | TONIC | 100% / 100% / 100% | 53.2 (81.7) | 70% | always-on tonic unit (44-82); higher when running fast / under blocks, lower near pipes 1-3 and in the x611 loop | high (tonic value unit) / medium (modulators) | R+A+B +0.124 (+6.6); R+B +0.078 (+4.2) | L+A -0.049 (-2.6); L+A+B -0.048 (-2.6) | +0.116 (+6.2) |
| 463 | LOW | 86% / 100% / 15% | 8.9 (34.8) | 80% | Mario stopped or hopping in front of an obstacle (pipe base, pipes 1-4); on in all LOW rows | medium-high | R+A+B +0.413 (+3.7); R+B +0.093 (+0.8) | L+A+B -0.113 (-1.0); L+A -0.072 (-0.6) | +0.210 (+1.9) |
| 322 | LOW | 85% / 100% / 7% | 14.5 (32.7) | 88% | Mario blocked at the foot of a tall pipe (3/4), screen static; ~15 in both retreat loops | high | L+A+B +0.163 (+2.4); L+A +0.139 (+2.0) | R+A+B -0.377 (-5.5); R+B -0.250 (-3.6) | -0.320 (-4.6) |
| 379 | LOW | 83% / 100% / 6% | 9.5 (17.8) | 90% | slow/static scene with a tall pipe 0-80 px ahead (pipe 3/4 zone); weaker sibling of 322 | medium | L+A+B +0.080 (+0.8); L+A +0.073 (+0.7) | R+A+B -0.229 (-2.2); R+B -0.061 (-0.6) | -0.240 (-2.3) |
| 93 | JUMP | 24% / 19% / 39% | 4.5 (34.2) | 24% | Mario in the air during a jump, strongest high up near the ?-block / brick rows | medium | R+A+B +0.194 (+0.9); R+B +0.075 (+0.3) | L+A -0.082 (-0.4); L+A+B -0.055 (-0.2) | +0.121 (+0.5) |
| 313 | HIGH-run | 22% / 5% / 100% | 21.3 (49.3) | 0% | running state: Mario at the scroll point moving right over open ground (speed/value unit) | high (regime) / low (object) | R+A+B +0.063 (+1.3); up +0.044 (+0.9) | L+A+B -0.123 (-2.6); L+A -0.053 (-1.1) | +0.167 (+3.6) |
| 480 | HIGH-run | 18% / 1% / 100% | 22.7 (45.6) | 0% | running-state unit, near-duplicate of 313/179 (r 0.98-1.0 with 79, 179, 234, 389, 313) | high (regime) / low (object) | L+B +0.054 (+1.2); L+A +0.027 (+0.6) | R+A+B -0.035 (-0.8); noop -0.027 (-0.6) | +0.190 (+4.3) |
| 179 | HIGH-run | 18% / 0% / 100% | 22.1 (51.5) | 0% | running-state unit, near-duplicate of 480/313 | high (regime) / low (object) | R+A+B +0.024 (+0.5); R+B +0.023 (+0.5) | noop -0.037 (-0.8); up -0.028 (-0.6) | +0.192 (+4.2) |
| 427 | HIGH-run | 18% / 1% / 99% | 14.3 (46.3) | 0% | running-state unit, extra-selective for the ?-block / brick zones | medium | L+A+B +0.075 (+1.1); L+A +0.048 (+0.7) | R+B -0.063 (-0.9); R -0.047 (-0.7) | +0.258 (+3.7) |
| 166 | HIGH-run | 18% / 0% / 99% | 18.5 (45.4) | 0% | generic running-state unit (r 0.98-0.99 with 248, 310, 234) | high (regime) / low (object) | R+A+B +0.118 (+2.2); R+B +0.070 (+1.3) | L+A+B -0.060 (-1.1); L -0.058 (-1.1) | +0.175 (+3.3) |
| 132 | HIGH-run | 17% / 0% / 98% | 19.9 (39.7) | 0% | running-state unit, strongest on the empty ground at the level start (x100-200) and after pipe 4 | medium | L+A +0.076 (+1.5); R+A+B +0.068 (+1.4) | R+B -0.124 (-2.5); R -0.072 (-1.4) | +0.215 (+4.3) |
| 305 | HIGH-run | 17% / 0% / 95% | 14.5 (36.6) | 0% | running-state unit, strongest just after clearing a tall pipe (coming down past pipe 3/4) | medium | R+A+B +0.092 (+1.3); L +0.047 (+0.7) | R+B -0.062 (-0.9); up -0.042 (-0.6) | +0.210 (+3.0) |
| 230 | HIGH-run | 15% / 0% / 92% | 15.2 (35.7) | 0% | running with clear ground ahead; suppressed whenever a pipe is ahead; peak = coming down past pipe 3 toward the Goomba pair | medium | L+A+B +0.078 (+1.2); down +0.076 (+1.2) | R+A+B -0.233 (-3.5); R+A -0.200 (-3.0) | +0.211 (+3.2) |
| 339 | HIGH-run | 14% / 0% / 82% | 14.1 (43.9) | 0% | running/jumping in open or brick areas; silent anywhere in the pipe 2-4 zone (x500-1000) | medium | R+B +0.161 (+2.3); R +0.049 (+0.7) | R+A+B -0.115 (-1.6); R+A -0.112 (-1.6) | -0.364 (-5.1) |
| 20 | HIGH-run | 13% / 0% / 78% | 13.6 (29.1) | 0% | running with the screen scrolling, mainly during/after jumps | medium | R+A +0.160 (+2.2); L+A +0.117 (+1.6) | R+A+B -0.312 (-4.2); noop -0.063 (-0.9) | +0.219 (+3.0) |
| 37 | HIGH-run | 12% / 0% / 73% | 7.3 (22.8) | 0% | weak running unit (not scroll-dependent): highest over pits and at the level start; silent at the first Goomba and at pipes | low-medium | L+A +0.145 (+1.1); noop +0.132 (+1.0) | R+A+B -0.613 (-4.5); R+B -0.192 (-1.4) | +0.110 (+0.8) |
| 189 | JUMP | 10% / 1% / 47% | 7.4 (32.1) | 1% | Mario high in the air near the upper bricks / ?-blocks (mid-jump, head at block height) | medium | L+A+B +0.165 (+1.2); L+A +0.162 (+1.2) | R+A -0.190 (-1.4); R+A+B -0.168 (-1.2) | +0.306 (+2.3) |
| 153 | JUMP | 9% / 0% / 44% | 8.1 (28.5) | 0% | take-off of a jump (first ~5 decisions after the A onset), mostly 25-50 px in front of tall pipes 3/4 | medium | R+A +0.212 (+1.7); A +0.045 (+0.4) | R+B -0.133 (-1.1); R+A+B -0.066 (-0.5) | +0.444 (+3.6) |
| 228 | JUMP | 7% / 0% / 40% | 10.2 (33.5) | 0% | Mario rising toward overhead blocks (?-block structure at the first Goomba, brick rows) | medium | R+A +0.102 (+1.0); L+B +0.027 (+0.3) | R+A+B -0.087 (-0.9); R+B -0.076 (-0.8) | -0.402 (-4.1) |
| 397 | RARE | 3% / 0% / 13% | 6.2 (32.1) | 0% | screen centre empty: level start with Mario left of the scroll point (slow), or Mario falling into a pit | low-medium | L+A +0.117 (+0.7); down +0.079 (+0.5) | R+A+B -0.353 (-2.2); R+B -0.062 (-0.4) | -0.600 (-3.7) |
| 421 | RARE | 2% / 0% / 11% | 4.3 (32.6) | 0% | Mario very high on screen (on/above the upper brick row); rare | low-medium | L+A +0.183 (+0.8); L+A+B +0.148 (+0.6) | R+A+B -0.269 (-1.2); R+A -0.232 (-1.0) | -0.538 (-2.3) |
| 139 | RARE | 1% / 0% / 5% | 3.6 (14.9) | 2% | closing in on the first Goomba (x240-306) during a jump; much more in the episodes that die there | low | L+A+B +0.124 (+0.4); up +0.101 (+0.4) | R+A -0.179 (-0.6); R+A+B -0.123 (-0.4) | -0.409 (-1.5) |

Groups: TONIC = always on; LOW = on in the stuck / pipe-blocked regime; HIGH-run = on while running right (Mario at the scroll point, screen scrolling; r 0.74-0.95 with Qmax); JUMP = on during jumps (by the jump-age proxy and the montages); RARE = < 3% of rows. All HIGH-run units are <= 1.3 at pipe bases and <= 0.04 in both stuck loops.

## Key points
- LOW regime (stuck / pipe-blocked): 463, 322, 379 are on in ~100% of LOW rows and nearly silent while running (HIGH rates 15%, 7%, 6%). Averaged over LOW rows their contributions to Q[L+A+B]-Q[R+A+B] conflict: 322 +8.0, 379 +3.0 vs 463 -4.8; the tonic 446 adds -8.8. Sum over all 512 units +2.6, 9.bias -0.49, recorded mean Q[L+A+B]-Q[R+A+B] in LOW rows +2.10.
- HIGH regime (running): the 11 HIGH-run units add a positive value term (column means +0.11..+0.26, but 339 -0.36; together about +28 on every Q at their mean activations) and split on A vs no-A. Mean contribution to Q[R+A+B]-Q[R+B] over HIGH rows: pro-A 132 +4.0, 446 +2.8, 305 +2.3, 427 +1.5; anti-A 230 -3.3, 339 -3.3, 20 -2.9, 37 -2.3 (all 512 units -0.7, 9.bias +0.20, recorded -0.54).
- Jump-phase units 93, 189, 153, 228 fire mostly within ~5-9 decisions of an A onset (153 at take-off, 228 rising under blocks, 189/93 high up near blocks); all four are active in the first-Goomba zone (x 230-320, means 4.4-14.4). 139 (rare, small) fires more in the 7 first-Goomba death episodes (4.1) than in survivors at the same x (1.1) and pushes against R+A / R+A+B.
- The two retreat loops are not identical for these units: 446 is 50.2 at x611 vs 57.1 at x812, 463 8.0 vs 10.6, 379 9.6 vs 11.2, 93 0.0 vs 1.9 (ep 24 only).

## x profiles (mean activation per 50-px bin, all rows, scaled to each unit's max bin)

```
scale: ' '<3%  .<15%  :<30%  -<45%  =<60%  +<75%  *<90%  #>=90% of the unit's max bin mean
x:          0    250  500  750  1000 1250 1500 1750
            |    |    |    |    |    |    |    |
u446   73.0 +**##**#*++++******#***####*#*##*#*#
u463   14.0  .   . .:-+*=-*.+#.. .-:+   .    =  
u322   14.9         :-==#*# ##   .:          .. 
u379   11.0          :-:*=+ #*..  :     -:   :: 
u93    22.4      :+=: .. :. .:.    .==#+=--:.= +
u313   43.0 =++*+*#*:-:. :.= .==-==+**++=+#+*==+
u480   42.8 -=+*++**-:.. :.= .=====++*++==#**==+
u179   44.1 -==+=+#*::.. ..= .=----=**++=+#**==+
u427   36.3 ::-==+#*::.. ..- .=::::=#*++=+*+*=:+
u166   41.6 -==+==*+-:.. ..= .=-:---=+=+==#+*===
u132   32.2 =+##*+++--:. ..+ .*+++==-*+=:-*=#-+=
u305   27.3 -=*+--=+--.. ..# .**+=:.:=*=.:*=#-==
u230   26.9 =+**+:+=:: . ..#  **:=---=.-::=-+-+=
u339   31.9 =-:=--**::.       :.-:::***#++#++:-+
u20    20.6  .*#*+#*-: .  .* .#+:--===.-:.***==*
u37    16.2 =*==-.:.::..  .:  -.:=.:..=#:=:=.:=:
u189   24.9     .--.: .. :.  . -:  :+##: = :.:.=
u153   13.6 .: ..#... .: +.  : -#: - .=. :     .
u228   26.6 .  ..=*=.              .+=*##=#-.- =
u397   13.1 -..    .. .          .=     #       
u421   16.2 .                     .:= .-#:.  -  
u139    2.4     :+-             + = #   : .  .  
```
Bins x600 and x800 are dominated by the stuck loops (7614 of 7821 and 1745 of 1899 rows); non-stuck means per bin are in `xmatrix.txt`. Pipes block at x 434 / 594 / 722 / 898; the first Goomba kills at x 305-313; pits near x 1104 and 1360.

## Activity by situation, and contribution to the key action differences

| unit | START x<76 (n=274) | RUN open (n=414) | JUMP age<=5 (n=1165) | GOOMBA x230-320 (n=230) | GOOMBA died-eps (n=53) | PIPE BASE (n=328) | LOOP x611 (n=7645) | LOOP x812 (n=1805) | RAB-RB in HIGH | RA-R in HIGH | LAB-RAB in LOW |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 446 | 54.8 | 59.7 | 63.7 | 64.3 | 61.9 | 53.7 | 50.2 | 57.1 | +2.83 | -0.76 | -8.81 |
| 463 | 0.3 | 0.4 | 0.7 | 0.4 | 1.6 | 15.3 | 8.0 | 10.6 | +0.19 | -0.03 | -4.75 |
| 322 | 0.0 | 0.1 | 0.4 | 0.0 | 0.0 | 13.3 | 15.2 | 14.4 | -0.04 | +0.02 | +7.99 |
| 379 | 0.0 | 0.2 | 0.2 | 0.0 | 0.0 | 6.6 | 9.6 | 11.2 | -0.03 | +0.01 | +2.98 |
| 93 | 0.0 | 0.1 | 4.6 | 4.4 | 1.8 | 0.7 | 0.0 | 1.9 | +0.44 | -0.27 | -0.11 |
| 313 | 26.0 | 26.4 | 26.5 | 34.0 | 28.4 | 1.3 | 0.0 | 0.0 | +0.72 | -0.37 | -0.06 |
| 480 | 18.6 | 21.6 | 26.0 | 30.9 | 24.9 | 1.1 | 0.0 | 0.0 | -0.31 | +0.75 | +0.00 |
| 179 | 19.0 | 20.3 | 24.8 | 30.3 | 24.7 | 1.2 | 0.0 | 0.0 | +0.03 | +0.67 | -0.00 |
| 427 | 9.3 | 10.2 | 16.7 | 23.5 | 18.3 | 1.2 | 0.0 | 0.0 | +1.53 | +0.39 | +0.00 |
| 166 | 17.5 | 18.8 | 19.4 | 20.9 | 14.7 | 1.2 | 0.0 | 0.0 | +0.96 | +0.08 | -0.00 |
| 132 | 16.5 | 20.7 | 21.2 | 21.2 | 15.6 | 0.7 | 0.0 | 0.0 | +4.05 | +2.93 | -0.00 |
| 305 | 11.6 | 15.5 | 14.3 | 9.2 | 4.5 | 0.4 | 0.0 | 0.0 | +2.28 | -0.44 | +0.00 |
| 230 | 14.2 | 17.5 | 12.7 | 10.8 | 6.1 | 0.7 | 0.0 | 0.0 | -3.32 | -3.41 | +0.00 |
| 339 | 15.2 | 10.6 | 12.1 | 15.8 | 12.5 | 0.1 | 0.0 | 0.0 | -3.26 | -1.90 | +0.00 |
| 20 | 0.0 | 6.9 | 11.7 | 14.2 | 7.8 | 0.5 | 0.0 | 0.0 | -2.90 | +1.78 | +0.00 |
| 37 | 10.3 | 9.1 | 4.9 | 2.3 | 0.8 | 0.1 | 0.0 | 0.0 | -2.33 | +0.03 | +0.00 |
| 189 | 0.1 | 0.8 | 4.4 | 7.5 | 5.8 | 0.1 | 0.0 | 0.1 | -0.23 | -0.48 | +0.01 |
| 153 | 1.8 | 1.5 | 4.3 | 8.2 | 6.7 | 0.0 | 0.0 | 0.0 | +0.19 | +0.61 | +0.00 |
| 228 | 2.2 | 1.1 | 5.1 | 14.4 | 11.8 | 0.0 | 0.0 | 0.0 | -0.05 | +0.54 | +0.00 |
| 397 | 4.5 | 2.1 | 0.3 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | -0.19 | -0.06 | +0.01 |
| 421 | 1.7 | 0.5 | 0.5 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 | -0.09 | -0.14 | +0.01 |
| 139 | 0.0 | 0.1 | 0.3 | 1.8 | 4.1 | 0.0 | 0.0 | 0.0 | -0.03 | -0.02 | +0.00 |
| all 512 |  |  |  |  |  |  |  |  | -0.74 | -0.22 | +2.59 |

Situations: START x<76 = before the screen scrolls; RUN open = HIGH, jump age >= 10, next pipe >= 120 px ahead; JUMP = HIGH and jump age <= 5; GOOMBA = non-stuck x 230-320 (all eps / the 7 eps that died there); PIPE BASE = non-stuck, within 5 px of a pipe's blocking x, v < 2; LOOP = stuck rows. Last 3 columns: mean over the given rows of h_u * (W9[a,u] - W9[b,u]), e.g. RAB-RB = contribution to Q[R+A+B]-Q[R+B] (positive = favours holding A); row 'all 512' = sum over all hidden units (without 9.bias).

## Units

### 446 - always-on tonic unit (44-82); higher when running fast / under blocks, lower near pipes 1-3 and in the x611 loop (confidence: high (tonic value unit) / medium (modulators))
- **Firing:** all 100.0% | LOW 100.0% | MID 100.0% | HIGH 100.0%; when active mean 53.19 (p10/p50/p90 49.5/50.4/61.2), max 81.7; activation mass LOW 77% / HIGH 18% / stuck loops 70%; mean when active in LOW 51.3, in HIGH 62.5.
- **x bins:** peaks x1300: 73.0, x1550: 72.2, x1250: 70.0, x1500: 69.6; loops x611 50.2, x812 57.1. On in every row. Speed profile (non-stuck): 48.5 moving left, 52.3 standing, 63.7 at >8 px/decision; corr(h,Qmax) 0.74. Lowest at pipes 1-2 (x450-600 bins 47.6-53.2) and in the x611 loop (50.2) but 57.1 in the x812 loop, so the two retreat loops differ by ~7 units of this big unit.
- **Where it looks:** mass cells (6,6) m2.9 +2.4, (6,2) m2.8 +2.2, (5,6) m2.4 +0.3; on/off drivers undefined (never off). Positive contribution in all but one cell (S>0 in 48/49 cells): a whole-screen detector, not an object detector. What lifts it from ~50 to 60+ (top vs bottom quartile) is the bottom-right ground (6,5) +2.3, (6,4) +1.4.
- **Montage** (`img/u446.png`, `img/u446_zoom.png`): Top rows: running under the ?-blocks/bricks (e23 x382 81.7, e2 x1301 81.2, e2 x1574 80.0, e25 x417, e15 x377). Weak rows: x611 loop (49.3-49.9) and e10 x486 44.0 / e22 x594 46.7 next to pipes 1-2. (Its ON-OFF and D panels are meaningless: it is never off; use `img/u446_mod.png`, whose top/bottom quartiles are mostly the x812 vs x611 loops.)
- **Output:** favours R+A+B +0.124 (+6.6), R+B +0.078 (+4.2); disfavours L+A -0.049 (-2.6), L+A+B -0.048 (-2.6); value +0.116 (+6.2 on every Q at mean act). R+A+B-R+B +0.045, R+A-R -0.012, L+A+B-R+A+B -0.172 per unit of activation. Large constant push to the right-run actions; R+A+B minus L+A+B = +0.172 per unit, so its swing 50 -> 60 adds +1.7 to R+A+B over L+A+B. Contributes -8.8 to Q[L+A+B]-Q[R+A+B] in LOW rows (the biggest counterweight to 322 among these 22 units) and +2.8 to Q[R+A+B]-Q[R+B] in HIGH rows.

### 463 - Mario stopped or hopping in front of an obstacle (pipe base, pipes 1-4); on in all LOW rows (confidence: medium-high)
- **Firing:** all 85.8% | LOW 100.0% | MID 78.4% | HIGH 15.1%; when active mean 8.91 (p10/p50/p90 6.8/8.1/10.9), max 34.8; activation mass LOW 95% / HIGH 1% / stuck loops 80%; mean when active in LOW 9.0, in HIGH 4.0.
- **x bins:** peaks x850: 14.0, x700: 11.9, x550: 10.8, x800: 10.5; loops x611 8.0, x812 10.6. Speed (non-stuck): 12.9 moving left, 14.1 standing, 8.4 slow, 4.5 medium, 0.6 fast. Pipe distance (non-stuck): 13.4 at a pipe base (0-4 px) vs 0.5-0.9 when the next pipe is >120 px ahead. Also weakly on at the episode start (x<100, ~0.4).
- **Where it looks:** mass cells (6,2) m7.5 -4.7, (6,1) m5.2 -3.1, (6,0) m4.0 -2.2; on-drivers (5,2) +3.1, (6,0) +2.9, (5,4) +2.8; off-drivers (6,2) -1.4, (0,4) -0.7. (5,2)/(5,3)/(5,4) = pipe foot and Mario in front of it; the bottom-row mass is negative (S -1.5..-4.7 at (6,0)-(6,3)).
- **Montage** (`img/u463.png`, `img/u463_zoom.png`): Top rows: Mario hopping at the left side of a pipe: e5 x894 34.8 and e24 x886 33.6 (pipe 4), e26 x695, e24 x722, e17 x718, e18 x722 (pipe 3), e23 x434 (pipe 1), e2 x1220/x1690 (blocks). Weak rows: the x611 loop (6.7-7.0).
- **Output:** favours R+A+B +0.413 (+3.7), R+B +0.093 (+0.8); disfavours L+A+B -0.113 (-1.0), L+A -0.072 (-0.6); value +0.210 (+1.9 on every Q at mean act). R+A+B-R+B +0.320, R+A-R -0.047, L+A+B-R+A+B -0.525 per unit of activation. Unlike 322/379 it pushes TOWARD R+A+B (+0.413 centered): -4.8 on Q[L+A+B]-Q[R+A+B] in LOW rows, partly cancelling 322 (+8.0) and 379 (+3.0).

### 322 - Mario blocked at the foot of a tall pipe (3/4), screen static; ~15 in both retreat loops (confidence: high)
- **Firing:** all 84.9% | LOW 100.0% | MID 86.3% | HIGH 7.2%; when active mean 14.50 (p10/p50/p90 13.4/14.9/15.8), max 32.7; activation mass LOW 96% / HIGH 0% / stuck loops 88%; mean when active in LOW 14.8, in HIGH 3.9.
- **x bins:** peaks x600: 14.9, x850: 14.5, x800: 14.0, x700: 13.7; loops x611 15.2, x812 14.4. corr(h,Qmax) -0.93. Pipe distance (non-stuck): 12.6 at the base -> 9.8 -> 9.0 -> 5.8 -> 0.1 (>120 px). Loops: 15.2 (x611) and 14.4 (x812); 88% of its activation mass is in stuck rows. Off while running (HIGH 7%).
- **Where it looks:** mass cells (5,3) m4.4 +2.6, (6,2) m4.4 -2.2, (5,4) m4.0 +3.7; on-drivers (5,4) +3.6, (6,3) +2.9, (5,5) +2.6; off-drivers (1,6) -0.7, (6,2) -0.7. 4th on-driver (2,3) +2.6. Together: the centre-bottom where the tall pipe stands when Mario is at its foot (or at the left edge after retreating) plus the sky above the pipe top.
- **Montage** (`img/u322.png`, `img/u322_zoom.png`): Top rows: e26 x693 32.7, e17 x721, e24 x722, e28 x718, e18 x722, e3/e4/e5 x722 (~25), e5 x894, e24 x886 = Mario at the foot of pipe 3 or 4. Weak: e23 x434 6.2 (short pipe 1), e6 x578 0.2, loops ~14.
- **Output:** favours L+A+B +0.163 (+2.4), L+A +0.139 (+2.0); disfavours R+A+B -0.377 (-5.5), R+B -0.250 (-3.6); value -0.320 (-4.6 on every Q at mean act). R+A+B-R+B -0.127, R+A-R +0.058, L+A+B-R+A+B +0.539 per unit of activation. Main retreat driver here: L+A+B minus R+A+B = +0.539 per unit (+7.8 at mean act); +8.0 on Q[L+A+B]-Q[R+A+B] averaged over LOW rows (all 512 units together: +2.6).

### 379 - slow/static scene with a tall pipe 0-80 px ahead (pipe 3/4 zone); weaker sibling of 322 (confidence: medium)
- **Firing:** all 83.0% | LOW 99.7% | MID 52.2% | HIGH 6.0%; when active mean 9.50 (p10/p50/p90 8.5/9.6/11.4), max 17.8; activation mass LOW 98% / HIGH 0% / stuck loops 90%; mean when active in LOW 9.7, in HIGH 2.8.
- **x bins:** peaks x800: 11.0, x600: 9.4, x850: 8.7, x700: 7.6; loops x611 9.6, x812 11.2. On in 99.7% of LOW rows; ~9.6 (x611 loop) and 11.2 (x812 loop); flat in pipe distance inside the loops. In LOW it is off in only 28 rows, 26 of them running fast into pipe 2 (e26 x592, e22 x589, v 10-12).
- **Where it looks:** mass cells (5,4) m3.0 +1.4, (3,3) m2.8 -0.9, (6,6) m2.4 +0.2; on-drivers (6,6) +1.6, (6,3) +1.5, (1,4) +1.2; off-drivers (1,6) -0.7, (6,2) -0.6. Diffuse (no on-driver above +1.6); per-row maxima often in the sky above/left of the pipe.
- **Montage** (`img/u379.png`, `img/u379_zoom.png`): Top rows: e5 x894 17.8, e17 x872 17.3, e26 x693, e17 x828, e4 x710, e5 x818, e18 x715, e24 x897: Mario standing or hopping a little in front of pipe 3/4. Weak: loops / pipe-4 base (8.8-9.1), e10 x499/x555 (~3.8).
- **Output:** favours L+A+B +0.080 (+0.8), L+A +0.073 (+0.7); disfavours R+A+B -0.229 (-2.2), R+B -0.061 (-0.6); value -0.240 (-2.3 on every Q at mean act). R+A+B-R+B -0.168, R+A-R +0.056, L+A+B-R+A+B +0.309 per unit of activation. +3.0 on Q[L+A+B]-Q[R+A+B] in LOW rows.

### 93 - Mario in the air during a jump, strongest high up near the ?-block / brick rows (confidence: medium)
- **Firing:** all 23.9% | LOW 19.0% | MID 59.4% | HIGH 39.0%; when active mean 4.55 (p10/p50/p90 1.2/2.0/11.5), max 34.2; activation mass LOW 33% / HIGH 53% / stuck loops 24%; mean when active in LOW 2.3, in HIGH 9.4.
- **x bins:** peaks x1300: 22.4, x300: 14.5, x1350: 13.7, x1250: 13.0; loops x611 0.0, x812 1.9. In HIGH rows: 4.2-4.9 when the last A onset was <=9 decisions ago vs 0.0 at >=16 (jump-age proxy). 58% of its active rows are in episode 24, almost all in the x812 hop loop where it idles around 2 (loop mean 1.9; 24% of its mass). Scroll split: 4.5 scrolling vs 0.9 running without scroll.
- **Where it looks:** mass cells (5,1) m2.8 +1.3, (5,3) m2.8 +1.2, (5,6) m2.5 +0.3; on-drivers (0,3) +2.1, (1,2) +1.3, (1,3) +1.3; off-drivers (5,5) -1.4, (4,6) -1.2. The on-drivers are the upper middle of the screen (where Mario's head and the high ?-block are during a jump); off-drivers lower right.
- **Montage** (`img/u93.png`, `img/u93_zoom.png`): Top rows: e5 x322 34.2, e28 x323 33.4, e2 x1686 31.5, e13 x344, e9 x297, e2 x346, e17 x298, e15 x377: Mario airborne under or beside the ?-blocks (v 5-12). HIGH rows where it is off: Mario on the ground (e2 x262, e23 x65).
- **Output:** favours R+A+B +0.194 (+0.9), R+B +0.075 (+0.3); disfavours L+A -0.082 (-0.4), L+A+B -0.055 (-0.2); value +0.121 (+0.5 on every Q at mean act). R+A+B-R+B +0.119, R+A-R -0.073, L+A+B-R+A+B -0.249 per unit of activation. At its top activations (~30) it adds about +5.8 to R+A+B over the mean, i.e. it supports holding R+A+B while airborne near blocks.

### 313 - running state: Mario at the scroll point moving right over open ground (speed/value unit) (confidence: high (regime) / low (object))
- **Firing:** all 22.3% | LOW 4.7% | MID 68.6% | HIGH 99.7%; when active mean 21.30 (p10/p50/p90 6.1/23.6/36.0), max 49.3; activation mass LOW 5% / HIGH 88% / stuck loops 0%; mean when active in LOW 6.4, in HIGH 26.8.
- **x bins:** peaks x300: 43.0, x1500: 42.7, x1250: 37.1, x1200: 37.0; loops x611 0.0, x812 0.0. corr(h,Qmax) 0.95, corr(h,speed) 0.70. Speed profile 4.5/3.3/10.1/14.5/27.0 (left, still, slow, medium, fast). Pipe distance: 1.9 at a pipe base -> 27-29 with no pipe within 120 px. Scroll split: 24.4 scrolling, 17.2 running without scroll, 3.5 standing.
- **Where it looks:** mass cells (6,6) m3.6 +2.2, (6,3) m3.6 +0.4, (6,0) m3.1 +2.1; on-drivers (5,4) +5.0, (6,3) +3.5, (5,3) +2.9; off-drivers (3,3) -0.9, (4,3) -0.7. On-drivers = bottom centre: Mario at the scroll point and the ground ahead of him; when active the largest terms are the bottom-row ground cells (scrolling ground texture).
- **Montage** (`img/u313.png`, `img/u313_zoom.png`): Top rows: e22 x312 49.3, e17 x1243, e10 x314, e9 x1238, e2 x1244 (jumping under the ?-blocks or bricks at full speed). Weak: next to pipes 1-3 (e2 x488 8.5, e18 x725 8.1, e24 x722 4.8). HIGH-off: approaching pipe 1 (x428-436).
- **Output:** favours R+A+B +0.063 (+1.3), up +0.044 (+0.9); disfavours L+A+B -0.123 (-2.6), L+A -0.053 (-1.1); value +0.167 (+3.6 on every Q at mean act). R+A+B-R+B +0.027, R+A-R -0.014, L+A+B-R+A+B -0.186 per unit of activation. Mostly a value term; anti L+A+B -0.123 (-2.6).

### 480 - running-state unit, near-duplicate of 313/179 (r 0.98-1.0 with 79, 179, 234, 389, 313) (confidence: high (regime) / low (object))
- **Firing:** all 18.3% | LOW 0.6% | MID 52.0% | HIGH 99.9%; when active mean 22.74 (p10/p50/p90 7.9/22.9/35.8), max 45.6; activation mass LOW 0% / HIGH 95% / stuck loops 0%; mean when active in LOW 1.6, in HIGH 25.3.
- **x bins:** peaks x1500: 42.8, x300: 35.9, x1250: 34.7, x350: 34.6; loops x611 0.0, x812 0.0. Speed profile 0.6/2.0/7.3/13.2/25.4; scroll split 23.3 vs 12.4 (running without scroll) vs 2.1 standing. Peaks x300-400 (~35) and x1500 (42.8); pipe zones x500-750 and x850 low (0.4-7.3).
- **Where it looks:** mass cells (6,3) m3.4 +1.5, (6,1) m3.3 +2.0, (6,6) m3.3 +2.8; on-drivers (5,4) +6.8, (6,3) +5.5, (5,3) +3.6; off-drivers (3,3) -1.4, (4,3) -0.8. Same pattern as 313: the bottom centre switches it on, bottom-row ground cells dominate when active.
- **Montage** (`img/u480.png`, `img/u480_zoom.png`): Top rows: e9 x375 45.6, e26 x363, e9 x1238, e2 x1244, e19 x361 (under ?-blocks/bricks). Weak: e24 x720 1.3, e26 x594 9.2, e9 x670 10.0 (pipes), e16 x38 16.9 (start).
- **Output:** favours L+B +0.054 (+1.2), L+A +0.027 (+0.6); disfavours R+A+B -0.035 (-0.8), noop -0.027 (-0.6); value +0.190 (+4.3 on every Q at mean act). R+A+B-R+B -0.012, R+A-R +0.030, L+A+B-R+A+B +0.033 per unit of activation. Almost a pure value unit: centered column within +-0.054.

### 179 - running-state unit, near-duplicate of 480/313 (confidence: high (regime) / low (object))
- **Firing:** all 18.1% | LOW 0.2% | MID 53.7% | HIGH 100.0%; when active mean 22.11 (p10/p50/p90 8.4/21.4/35.8), max 51.5; activation mass LOW 0% / HIGH 95% / stuck loops 0%; mean when active in LOW 4.1, in HIGH 24.2.
- **x bins:** peaks x1500: 44.1, x300: 40.3, x1200: 36.4, x350: 36.1; loops x611 0.0, x812 0.0. Speed profile 0.7/2.1/7.5/12.7/24.2; scroll split 22.2 vs 12.2 vs 2.2. Highest at x300-350 (36-40) and x1200-1600 (25-44).
- **Where it looks:** mass cells (6,6) m3.0 +2.4, (6,3) m2.9 +1.4, (6,1) m2.6 +1.6; on-drivers (5,4) +5.8, (6,3) +5.1, (5,3) +3.7; off-drivers (3,3) -1.5, (4,3) -1.1. As 313; within active rows the strength is modulated by (3,3) +1.5 (blocks above the centre).
- **Montage** (`img/u179.png`, `img/u179_zoom.png`): Top rows: e2 x346 51.5, e13 x344 51.5, e19 x349, e2 x1244, e2 x1511, e17 x1243 (jumping into ?-blocks/bricks). Weak: e10 x549 1.0, e17 x706 0.5 (pipes), e24 x884 5.1.
- **Output:** favours R+A+B +0.024 (+0.5), R+B +0.023 (+0.5); disfavours noop -0.037 (-0.8), up -0.028 (-0.6); value +0.192 (+4.2 on every Q at mean act). R+A+B-R+B +0.001, R+A-R +0.028, L+A+B-R+A+B -0.007 per unit of activation. Almost a pure value unit: centered column within +-0.04.

### 427 - running-state unit, extra-selective for the ?-block / brick zones (confidence: medium)
- **Firing:** all 18.0% | LOW 0.7% | MID 44.9% | HIGH 99.4%; when active mean 14.33 (p10/p50/p90 3.8/11.8/28.3), max 46.3; activation mass LOW 0% / HIGH 96% / stuck loops 0%; mean when active in LOW 1.1, in HIGH 15.9.
- **x bins:** peaks x1200: 36.3, x300: 34.8, x1250: 31.6, x1500: 30.8; loops x611 0.0, x812 0.0. x300 bin 34.8 and x1200 36.3 vs 9-17 at x0-200 and x900-1150; scroll split 14.7 vs 6.6 vs 1.4. Off in only 13 HIGH rows (x400-1110).
- **Where it looks:** mass cells (6,3) m2.9 +1.3, (5,3) m2.3 -1.1, (3,3) m2.1 +1.2; on-drivers (6,3) +4.2, (5,4) +4.0, (5,3) +2.4; off-drivers (4,4) -2.0, (4,3) -0.9. As 313; strength modulated (top vs bottom quartile) by (2,3) +1.9, (3,3) +1.6 = blocks / Mario at mid height above the centre.
- **Montage** (`img/u427.png`, `img/u427_zoom.png`): Top rows: e13 x344 46.3, e2 x346, e17 x1243, e2 x1244, e9 x1226, e19 x349: Mario jumping into the ?-blocks/bricks. Weak: e17 x803 0.4, e23 x437 4.6, e6 x594 8.2, e10 x116 5.5.
- **Output:** favours L+A+B +0.075 (+1.1), L+A +0.048 (+0.7); disfavours R+B -0.063 (-0.9), R -0.047 (-0.7); value +0.258 (+3.7 on every Q at mean act). R+A+B-R+B +0.096, R+A-R +0.024, L+A+B-R+A+B +0.042 per unit of activation. +1.5 on Q[R+A+B]-Q[R+B] in HIGH rows.

### 166 - generic running-state unit (r 0.98-0.99 with 248, 310, 234) (confidence: high (regime) / low (object))
- **Firing:** all 17.6% | LOW 0.2% | MID 45.6% | HIGH 99.2%; when active mean 18.54 (p10/p50/p90 6.0/18.6/29.8), max 45.4; activation mass LOW 0% / HIGH 96% / stuck loops 0%; mean when active in LOW 2.6, in HIGH 20.2.
- **x bins:** peaks x1500: 41.6, x300: 32.2, x1550: 31.0, x350: 30.2; loops x611 0.0, x812 0.0. Speed profile 0.7/1.9/7.0/10.3/19.2; scroll split 17.6 vs 10.6 vs 2.0; peaks x1500 (41.6), x300-350 (30-32). HIGH-off rows: running fast toward pipe 2 (x514-557).
- **Where it looks:** mass cells (6,6) m3.5 +2.5, (6,3) m3.2 +1.7, (6,0) m2.9 +1.7; on-drivers (6,3) +5.2, (5,4) +4.9, (5,3) +2.7; off-drivers (4,3) -1.7, (3,3) -1.2. As 313 (bottom centre switches it on; bottom-row ground dominates when active).
- **Montage** (`img/u166.png`, `img/u166_zoom.png`): Top rows: e2 x1511 45.4, e13 x344, e26 x363, e2 x346, e9 x375 (?-blocks/bricks). Weak: e12 x434 6.4, e10 x592 4.3, e2 x671 3.1 (pipes).
- **Output:** favours R+A+B +0.118 (+2.2), R+B +0.070 (+1.3); disfavours L+A+B -0.060 (-1.1), L -0.058 (-1.1); value +0.175 (+3.3 on every Q at mean act). R+A+B-R+B +0.048, R+A-R +0.004, L+A+B-R+A+B -0.178 per unit of activation. Favours the right-run actions over the left ones.

### 132 - running-state unit, strongest on the empty ground at the level start (x100-200) and after pipe 4 (confidence: medium)
- **Firing:** all 17.2% | LOW 0.1% | MID 40.6% | HIGH 98.5%; when active mean 19.86 (p10/p50/p90 7.5/19.5/31.1), max 39.7; activation mass LOW 0% / HIGH 97% / stuck loops 0%; mean when active in LOW 0.7, in HIGH 21.4.
- **x bins:** peaks x150: 31.4, x100: 30.7, x1500: 28.9, x900: 26.5; loops x611 0.0, x812 0.0. x100-200 bins 30.7-31.4, x900 26.5, but 7.4-10.2 under the bricks at x1400-1450. Scroll split 19.2 vs 10.7 vs 1.7.
- **Where it looks:** mass cells (6,0) m4.5 +3.3, (6,3) m4.0 +1.7, (6,6) m4.0 +3.2; on-drivers (5,4) +5.5, (6,3) +4.8, (6,5) +2.4; off-drivers (0,4) -1.0, (0,6) -1.0. As 313; the bottom-row ground cells carry most of its activation (largest S: (6,0) +3.3, (6,6) +3.2, (6,1) +2.5).
- **Montage** (`img/u132.png`, `img/u132_zoom.png`): All 12 top rows are x106-185 (e4 x176 39.7, e26 x125, e17 x142, e11 x180): Mario running/jumping over empty ground. Weak: e21 x876 1.8, e2 x565 2.7, e11 x306 3.3, e4 x435 8.5 (pipes, first Goomba).
- **Output:** favours L+A +0.076 (+1.5), R+A+B +0.068 (+1.4); disfavours R+B -0.124 (-2.5), R -0.072 (-1.4); value +0.215 (+4.3 on every Q at mean act). R+A+B-R+B +0.192, R+A-R +0.139, L+A+B-R+A+B -0.019 per unit of activation. Pushes A: R+A+B minus R+B +0.192 (+3.8 at mean act) and R+A minus R +0.139 (+2.8); the largest pro-A contributor in HIGH rows here (+4.0 on Q[R+A+B]-Q[R+B] on average).

### 305 - running-state unit, strongest just after clearing a tall pipe (coming down past pipe 3/4) (confidence: medium)
- **Firing:** all 16.6% | LOW 0.0% | MID 39.6% | HIGH 95.1%; when active mean 14.51 (p10/p50/p90 4.5/13.7/24.9), max 36.6; activation mass LOW 0% / HIGH 96% / stuck loops 0%; mean when active in LOW 0.0, in HIGH 15.6.
- **x bins:** peaks x750: 25.1, x950: 24.5, x1300: 24.3, x100: 23.1; loops x611 0.0, x812 0.0. x750 25.1, x900-950 22-25, but 3.2-4.3 at x1150-1200 and 2.9 at x1400 (brick rows). In the first-Goomba zone 4.5 in the death episodes vs 10.6 in the others.
- **Where it looks:** mass cells (6,0) m4.0 +2.6, (6,3) m4.0 +2.6, (6,6) m3.6 +2.9; on-drivers (6,3) +5.2, (5,4) +3.3, (4,4) +2.0; off-drivers (0,6) -1.2, (0,4) -1.1. As 313; its off-drivers are the top row (0,4)-(0,6) (high bricks / blocks), matching its weakness under the brick rows.
- **Montage** (`img/u305.png`, `img/u305_zoom.png`): Top rows: e17 x968 36.6, e5 x791, e9 x792, e2 x790, e12 x791, e2 x954, e12 x944, e20 x781 = Mario landing past pipe 3 or 4. Weak: e18 x723 2.9, e2 x685 3.3, e15 x722 4.8 (pipe bases). HIGH-off: under bricks (e12 x1219, e17 x1408), pipes 1-2.
- **Output:** favours R+A+B +0.092 (+1.3), L +0.047 (+0.7); disfavours R+B -0.062 (-0.9), up -0.042 (-0.6); value +0.210 (+3.0 on every Q at mean act). R+A+B-R+B +0.154, R+A-R -0.030, L+A+B-R+A+B -0.085 per unit of activation. Pro-A: +2.3 on Q[R+A+B]-Q[R+B] in HIGH rows.

### 230 - running with clear ground ahead; suppressed whenever a pipe is ahead; peak = coming down past pipe 3 toward the Goomba pair (confidence: medium)
- **Firing:** all 15.5% | LOW 0.0% | MID 26.9% | HIGH 91.5%; when active mean 15.21 (p10/p50/p90 5.1/15.2/24.5), max 35.7; activation mass LOW 0% / HIGH 97% / stuck loops 0%; mean when active in LOW 0.1, in HIGH 15.9.
- **x bins:** peaks x750: 26.9, x950: 23.8, x150: 22.7, x100: 22.4; loops x611 0.0, x812 0.0. Pipe distance (non-stuck): 0.9, 1.8, 2.5, 7.5, 15.4, 15.3 for 0-4, 5-24, 25-59, 60-119, 120-299, >300 px. x: 22.4-22.7 at x100-200, 7.7 at x250, 0.4-0.8 at x500-600, 26.9 at x750, 20-24 at x900-950.
- **Where it looks:** mass cells (6,0) m4.6 +2.1, (6,1) m3.7 +1.8, (6,6) m3.7 +2.9; on-drivers (6,3) +6.7, (5,4) +5.2, (6,0) +2.8; off-drivers (0,4) -1.6, (4,3) -1.3. As 313; off-drivers (0,4) = high blocks and (4,3) = the height of a tall pipe top in front of Mario.
- **Montage** (`img/u230.png`, `img/u230_zoom.png`): Top rows: e9 x792 35.7, e2 x790, e5 x791, e17 x968, e12 x791, e21 x791 = Mario in the air just past pipe 3 (or 4) with Goombas ahead. Weak: e24 x722 7.8, e12 x588 7.1, e6 x594 3.3 (pipe bases), e10 x278 8.4. HIGH-off: in the air toward pipe 2 (x533-549).
- **Output:** favours L+A+B +0.078 (+1.2), down +0.076 (+1.2); disfavours R+A+B -0.233 (-3.5), R+A -0.200 (-3.0); value +0.211 (+3.2 on every Q at mean act). R+A+B-R+B -0.227, R+A-R -0.234, L+A+B-R+A+B +0.311 per unit of activation. Anti-jump: R+A+B -0.233 and R+A -0.200; -3.3 on Q[R+A+B]-Q[R+B] and -3.4 on Q[R+A]-Q[R] in HIGH rows (with 339 the largest anti-A units here).

### 339 - running/jumping in open or brick areas; silent anywhere in the pipe 2-4 zone (x500-1000) (confidence: medium)
- **Firing:** all 13.5% | LOW 0.0% | MID 13.7% | HIGH 82.5%; when active mean 14.13 (p10/p50/p90 4.5/14.0/24.9), max 43.9; activation mass LOW 0% / HIGH 97% / stuck loops 0%; mean when active in LOW 16.6, in HIGH 14.3.
- **x bins:** peaks x1500: 31.9, x1350: 29.0, x1250: 28.3, x1300: 26.5; loops x611 0.0, x812 0.0. x300-400 25, x1200-1600 21-32, but <=5 everywhere in x500-1000 even while running (x750: 0.2 where 230/305 peak). HIGH-off rows (360) are 97% at x400-1000.
- **Where it looks:** mass cells (6,1) m2.9 +1.3, (6,2) m2.9 +1.0, (6,0) m2.6 +2.2; on-drivers (5,3) +6.0, (5,4) +4.2, (6,3) +4.0; off-drivers (3,3) -1.1, (4,4) -1.0. As 313 but centred one cell left ((5,3) strongest); strength modulated by (3,3) +1.9, (2,3) +1.6, (2,2) +1.6 (blocks / Mario above the centre).
- **Montage** (`img/u339.png`, `img/u339_zoom.png`): Top rows: e2 x346 43.9, e13 x344, e9 x1238, e2 x1244, e17 x1243, e22 x368, e2 x1511, e17 x1370: Mario jumping into the ?-blocks/bricks. Weak: e3 x140 6.0, e27 x174/x274, e12 x588 2.0. HIGH-off: e26 x747/x966, e12 x609, e9 x643 (pipes on screen).
- **Output:** favours R+B +0.161 (+2.3), R +0.049 (+0.7); disfavours R+A+B -0.115 (-1.6), R+A -0.112 (-1.6); value -0.364 (-5.1 on every Q at mean act). R+A+B-R+B -0.276, R+A-R -0.161, L+A+B-R+A+B +0.130 per unit of activation. 'Run, release A': R+B +0.161 / R+A+B -0.115 / R+A -0.112 (-3.3 on Q[R+A+B]-Q[R+B] in HIGH rows); also a NEGATIVE value term (-0.364).

### 20 - running with the screen scrolling, mainly during/after jumps (confidence: medium)
- **Firing:** all 13.1% | LOW 0.2% | MID 16.8% | HIGH 78.5%; when active mean 13.58 (p10/p50/p90 3.3/14.4/22.7), max 29.1; activation mass LOW 0% / HIGH 99% / stuck loops 0%; mean when active in LOW 0.3, in HIGH 14.4.
- **x bins:** peaks x300: 20.6, x150: 20.6, x900: 20.1, x750: 18.5; loops x611 0.0, x812 0.0. Scroll split 11.1 scrolling vs 2.9 running without scroll (0.0 at x<50, before scrolling starts). HIGH rows: 11.5-14.0 when the last A onset is <=15 decisions old vs 5.8 later.
- **Where it looks:** mass cells (6,0) m4.3 +2.7, (6,1) m3.9 +2.4, (6,6) m3.6 +3.2; on-drivers (6,3) +6.6, (5,4) +5.3, (6,0) +3.3; off-drivers (4,5) -1.5, (4,3) -1.5. As 313; off-drivers (4,5), (4,3) are at the height of tall pipe tops.
- **Montage** (`img/u20.png`, `img/u20_zoom.png`): Top rows: e2 x954 29.1, e17 x951, e26 x363, e25 x339, e10 x302, e5 x780 (airborne after pipe 3/4 or near the ?-blocks). Weak: e24 x723 0.4, e4 x435 4.8, e17 x878 3.1 (pipe bases), e28 x86 0.4.
- **Output:** favours R+A +0.160 (+2.2), L+A +0.117 (+1.6); disfavours R+A+B -0.312 (-4.2), noop -0.063 (-0.9); value +0.219 (+3.0 on every Q at mean act). R+A+B-R+B -0.257, R+A-R +0.158, L+A+B-R+A+B +0.402 per unit of activation. Prefers R+A over R+A+B: -2.9 on Q[R+A+B]-Q[R+B] but +1.8 on Q[R+A]-Q[R] in HIGH rows.

### 37 - weak running unit (not scroll-dependent): highest over pits and at the level start; silent at the first Goomba and at pipes (confidence: low-medium)
- **Firing:** all 12.2% | LOW 0.2% | MID 16.9% | HIGH 72.8%; when active mean 7.34 (p10/p50/p90 1.9/7.3/13.0), max 22.8; activation mass LOW 0% / HIGH 96% / stuck loops 0%; mean when active in LOW 0.7, in HIGH 7.6.
- **x bins:** peaks x1350: 16.2, x50: 12.4, x0: 9.0, x1450: 8.9; loops x611 0.0, x812 0.0. x0-100 9-12, x250-400 1.0-2.7, x600-900 0-3, x1050 8.3, x1350 16.2. Scroll split 4.1 scrolling vs 5.6 running without scroll. First-Goomba zone: 0.8 in the death episodes vs 2.7 in the others.
- **Where it looks:** mass cells (6,6) m3.5 +2.6, (6,3) m2.6 +1.4, (6,5) m2.6 +2.3; on-drivers (6,3) +5.9, (6,4) +2.3, (4,4) +2.1; off-drivers (5,2) -2.0, (5,3) -1.5. (6,3) = ground just ahead of Mario; off-drivers (5,2)/(5,3) = objects just above the ground at Mario's column.
- **Montage** (`img/u37.png`, `img/u37_zoom.png`): Top rows: e17 x1370 22.8, e2 x1383 20.5 (over the second pit), e9 x1084 17.8, e12 x1068 17.0 (before the first pit), e19 x66, e9 x452. Weak: e18 x724 1.4, e21 x551 2.2, e21 x323 1.5.
- **Output:** favours L+A +0.145 (+1.1), noop +0.132 (+1.0); disfavours R+A+B -0.613 (-4.5), R+B -0.192 (-1.4); value +0.110 (+0.8 on every Q at mean act). R+A+B-R+B -0.421, R+A-R +0.005, L+A+B-R+A+B +0.695 per unit of activation. Strongest anti-R+A+B unit of this set: -0.613 per unit (-4.5 at mean act); -2.3 on Q[R+A+B]-Q[R+B] in HIGH rows.

### 189 - Mario high in the air near the upper bricks / ?-blocks (mid-jump, head at block height) (confidence: medium)
- **Firing:** all 10.1% | LOW 0.8% | MID 49.0% | HIGH 47.0%; when active mean 7.38 (p10/p50/p90 0.7/6.4/15.8), max 32.1; activation mass LOW 2% / HIGH 72% / stuck loops 1%; mean when active in LOW 2.5, in HIGH 7.3.
- **x bins:** peaks x1250: 24.9, x1300: 24.0, x1200: 15.9, x1450: 13.7; loops x611 0.0, x812 0.1. Jump-age proxy: 3.6-4.3 at <=5 decisions after the A onset vs 0.26 at >=16. x1250-1300 24-25 (upper brick row), x300 9.9. Co-active with 153 (r 0.66) and 93 (0.65). Scroll split 4.6 vs 1.0.
- **Where it looks:** mass cells (6,4) m2.8 +1.8, (6,3) m2.7 +2.1, (5,1) m2.2 -0.4; on-drivers (5,4) +1.7, (6,4) +1.7, (0,6) +1.4; off-drivers (5,3) -1.2, (5,1) -0.7. Besides (5,4)/(6,4), the upper right (0,6), (1,6), (1,4) (+1.4 each) = the upper brick row / Mario high up.
- **Montage** (`img/u189.png`, `img/u189_zoom.png`): Top rows: e17 x1311 32.1, e2 x1289 30.3, e5 x322 30.2, e28 x323, e6 x310, e17 x1266: Mario's head at the brick / ?-block row. Weak: e24 x845 0.4, e28 x429 1.1, e2 x107 1.2.
- **Output:** favours L+A+B +0.165 (+1.2), L+A +0.162 (+1.2); disfavours R+A -0.190 (-1.4), R+A+B -0.168 (-1.2); value +0.306 (+2.3 on every Q at mean act). R+A+B-R+B -0.067, R+A-R -0.139, L+A+B-R+A+B +0.333 per unit of activation. Against right-jumps while high in the air: R+A -0.190, R+A+B -0.168; for L+A+B / L+A (+0.16).

### 153 - take-off of a jump (first ~5 decisions after the A onset), mostly 25-50 px in front of tall pipes 3/4 (confidence: medium)
- **Firing:** all 8.8% | LOW 0.0% | MID 46.0% | HIGH 43.7%; when active mean 8.06 (p10/p50/p90 0.8/5.8/18.5), max 28.5; activation mass LOW 0% / HIGH 64% / stuck loops 0%; mean when active in LOW 0.0, in HIGH 6.7.
- **x bins:** peaks x1000: 13.6, x250: 12.7, x650: 8.2, x1300: 6.4; loops x611 0.0, x812 0.0. Jump-age proxy: 4.7 (1-2), 3.8 (3-5), <=1.1 later. x650 8.2, x1000 13.6, x250 12.7 (jump at the first Goomba).
- **Where it looks:** mass cells (6,3) m3.7 +2.3, (6,4) m2.8 +0.8, (5,6) m2.5 -0.8; on-drivers (5,4) +7.6, (5,2) +3.5, (6,3) +2.6; off-drivers (5,5) -1.2, (4,5) -1.1. (5,4) dominates (+7.6), then (5,2), (6,3), (4,3) +2.2: Mario lifting off just above the ground near the centre.
- **Montage** (`img/u153.png`, `img/u153_zoom.png`): Top rows: e9 x855 28.5, e12 x848, e9 x699, e22 x694, e5 x847, e2 x851, e2 x685, e5 x698: Mario just leaving the ground before pipe 3 or 4 (age 1-3). Weak: start of level (e26 x3, e6 x36, e20 x23 ~1).
- **Output:** favours R+A +0.212 (+1.7), A +0.045 (+0.4); disfavours R+B -0.133 (-1.1), R+A+B -0.066 (-0.5); value +0.444 (+3.6 on every Q at mean act). R+A+B-R+B +0.067, R+A-R +0.211, L+A+B-R+A+B +0.007 per unit of activation. Keeps A without B during the take-off: R+A minus R +0.211, R+A minus R+B +0.345; large value term (+0.444).

### 228 - Mario rising toward overhead blocks (?-block structure at the first Goomba, brick rows) (confidence: medium)
- **Firing:** all 6.8% | LOW 0.0% | MID 11.4% | HIGH 40.3%; when active mean 10.19 (p10/p50/p90 1.4/7.5/22.8), max 33.5; activation mass LOW 1% / HIGH 94% / stuck loops 0%; mean when active in LOW 23.5, in HIGH 10.4.
- **x bins:** peaks x1500: 26.6, x1400: 25.5, x1350: 24.0, x300: 21.3; loops x611 0.0, x812 0.0. x250-350 13-21, x1200-1550 11-27, ~0 elsewhere. First-Goomba zone: active in 98% of the last 6 rows of the 7 death episodes (mean 12.7) and 83% of survivor rows (15.2).
- **Where it looks:** mass cells (3,6) m2.9 +0.9, (5,2) m2.9 +0.2, (0,0) m2.7 +0.8; on-drivers (5,3) +6.6, (5,1) +2.8, (5,4) +2.6; off-drivers (4,4) -1.5, (5,2) -1.5. Plus the upper band (0,4) +2.4, (0,5) +2.2 (high ?-block / bricks).
- **Montage** (`img/u228.png`, `img/u228_zoom.png`): Top rows: e21 x299 33.5, e18 x291, e25 x303, e22 x291, e17 x1347, e28 x299, e10 x302, e2 x1301: Mario 2-5 decisions into a jump just below the ?-blocks/bricks. Weak: e19 x454 3.2, e26 x17 2.1, e22 x173 1.5.
- **Output:** favours R+A +0.102 (+1.0), L+B +0.027 (+0.3); disfavours R+A+B -0.087 (-0.9), R+B -0.076 (-0.8); value -0.402 (-4.1 on every Q at mean act). R+A+B-R+B -0.011, R+A-R +0.128, L+A+B-R+A+B +0.111 per unit of activation. Small action effect (R+A +0.102, R+A+B -0.087) but a large NEGATIVE value term (-0.402 -> -4.1 on every Q).

### 397 - screen centre empty: level start with Mario left of the scroll point (slow), or Mario falling into a pit (confidence: low-medium)
- **Firing:** all 2.7% | LOW 0.1% | MID 12.5% | HIGH 13.3%; when active mean 6.18 (p10/p50/p90 1.0/6.0/8.9), max 32.1; activation mass LOW 10% / HIGH 63% / stuck loops 0%; mean when active in LOW 30.5, in HIGH 5.0.
- **x bins:** peaks x1400: 13.1, x1100: 7.5, x0: 5.8, x400: 1.0; loops x611 0.0, x812 0.0. Never active in the loops. About 55% of its activation mass is at x0-50 (mean 5.8); top 2 rows are pit deaths (Q -9 / -7). Speed: ~1 when slow vs 0.1 at >8 px/decision. Pre-activation when off averages -110.
- **Where it looks:** mass cells (6,0) m5.9 -2.1, (5,0) m2.6 -2.2, (1,3) m2.5 +1.7; on-drivers (5,2) +16.3, (4,3) +16.1, (5,3) +14.2; off-drivers (0,5) -0.5, (1,4) -0.5. Inhibited by the centre: the huge on-driver values are cells whose (mostly negatively weighted) features are ABSENT when it fires; its positive terms are top-left (0,1) +2.2, (0,2) +1.8.
- **Montage** (`img/u397.png`, `img/u397_zoom.png`): Top rows: e26 x1122 32.1, e17 x1410 29.5 (Mario dropping into the pits), e6 x399 13.4, e10 x106 12.4, e21 x521, e2 x18, e21 x21. Weak: e16 x67, e25 x46, e22 x47 (level start).
- **Output:** favours L+A +0.117 (+0.7), down +0.079 (+0.5); disfavours R+A+B -0.353 (-2.2), R+B -0.062 (-0.4); value -0.600 (-3.7 on every Q at mean act). R+A+B-R+B -0.291, R+A-R -0.085, L+A+B-R+A+B +0.421 per unit of activation. Anti R+A+B (-0.353) with a negative value term (-0.600).

### 421 - Mario very high on screen (on/above the upper brick row); rare (confidence: low-medium)
- **Firing:** all 2.1% | LOW 0.1% | MID 6.8% | HIGH 11.1%; when active mean 4.33 (p10/p50/p90 0.6/2.9/9.7), max 32.6; activation mass LOW 11% / HIGH 73% / stuck loops 0%; mean when active in LOW 18.7, in HIGH 3.8.
- **x bins:** peaks x1400: 16.2, x1200: 9.7, x1650: 6.8, x1350: 5.4; loops x611 0.0, x812 0.0. x1400 bin 16.2, x1200 9.7; co-active with 298 (r 0.59) and 397 (0.48). Slight activity at the level start (x<50 2.3).
- **Where it looks:** mass cells (6,0) m5.1 -3.4, (6,1) m4.5 -0.7, (5,2) m2.8 -0.1; on-drivers (5,2) +8.6, (6,2) +4.3, (5,3) +4.0; off-drivers (4,4) -1.8, (4,5) -1.6. The on-drivers are Mario's usual ground spot being empty, plus the upper right (0,4) +2.4, (1,6) +1.9; when active the largest positive terms are (1,4)-(1,6) ~+1.3.
- **Montage** (`img/u421.png`, `img/u421_zoom.png`): Top rows: e17 x1410 32.6 (Q -3, before the pit), e12 x1222 29.1, e2 x1686 27.0, e9 x1202, e17 x1195, e2 x1204, e2 x1404: Mario up at the upper brick row. Weak: e6 x40, e21 x4, e9 x29 (start), e21 x514.
- **Output:** favours L+A +0.183 (+0.8), L+A+B +0.148 (+0.6); disfavours R+A+B -0.269 (-1.2), R+A -0.232 (-1.0); value -0.538 (-2.3 on every Q at mean act). R+A+B-R+B -0.206, R+A-R -0.344, L+A+B-R+A+B +0.418 per unit of activation. Against right-jumps (R+A+B -0.269, R+A -0.232), for L+A / L+A+B; negative value term (-0.538).

### 139 - closing in on the first Goomba (x240-306) during a jump; much more in the episodes that die there (confidence: low)
- **Firing:** all 1.2% | LOW 0.4% | MID 3.4% | HIGH 5.1%; when active mean 3.60 (p10/p50/p90 0.4/2.8/7.5), max 14.9; activation mass LOW 12% / HIGH 72% / stuck loops 2%; mean when active in LOW 1.9, in HIGH 4.0.
- **x bins:** peaks x1200: 2.4, x250: 1.8, x1000: 1.8, x1100: 1.2; loops x611 0.0, x812 0.0. First-Goomba zone (x230-320): mean 4.1 in the 7 death episodes (active in 83% of their last 6 rows, 7.2-14.9 in the final row of 5 of 7) vs 1.1 in the other episodes (33%). Also x1014-1021 (~8).
- **Where it looks:** mass cells (5,3) m4.2 -0.3, (6,0) m3.9 +3.0, (6,1) m3.8 -0.7; on-drivers (2,6) +4.3, (0,4) +3.0, (0,5) +2.7; off-drivers (5,2) -2.8, (6,3) -1.7. Upper right (plus (3,6) +2.7); its off-drivers are Mario's usual ground spot.
- **Montage** (`img/u139.png`, `img/u139_zoom.png`): Top rows: e0 x301 14.9 (Q 13, dies), e11 x258 14.0, e16 x247 13.7, e16 x306 11.7 (Q 10, dies), e11 x306 11.1 (Q 8, dies), e15 x244, e23 x243. Weak: e19 x241 0.7, e15 x292 0.9, e24 x826 0.7.
- **Output:** favours L+A+B +0.124 (+0.4), up +0.101 (+0.4); disfavours R+A -0.179 (-0.6), R+A+B -0.123 (-0.4); value -0.409 (-1.5 on every Q at mean act). R+A+B-R+B -0.127, R+A-R -0.100, L+A+B-R+A+B +0.247 per unit of activation. Against right-jumps (R+A -0.179, R+A+B -0.123), for L+A+B / up; at 15 it moves R+A by -2.7: too small to matter now.

## Caveats
- Descriptions come from montages (pictures are 84x84 grayscale, Mario ~5x6 px) plus summary statistics; 'airborne' relies on the jump-age proxy and visual inspection, not on a measured Mario y. Statements about specific objects (pits, Goombas, blocks) are medium/low confidence; regime statements (LOW vs HIGH, speed, scrolling) are well supported.
- The HIGH-run units are highly redundant over all rows (pairwise r 0.86-0.99 for 313/480/179/427/166/132) because they all switch with the regime; their top rows are the same few moments (jumping under the ?-blocks at x 330-375 and the bricks at x 1222-1244, Qmax 100-117), so 'top row' differences between them are weak evidence. Within HIGH rows they split: 313/480/179 r 0.88-0.95; a 'blocks overhead' pair 427/339 (r 0.78 with each other, 0.75-0.89 with 179); an 'open ground / past a pipe' group 132/305/230 (r 0.63-0.73); 37 is unrelated to all of them (r -0.16..0.24). See `corr_high.py`.
- 'Weak rows' of LOW units are mostly the stuck loops; of HIGH units mostly rows near pipes. All numbers are from 30 games of one baseline call; the x>1000 bins have few rows (3-30).