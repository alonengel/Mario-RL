# Linear-7 hidden units: what they represent, how they push the 12 actions, and where to edit

Area: `work/analysis/units/` (call 0, 13143 decisions, offline only). Every number below comes from the scripts listed in
section 9. "Playing" = max Q >= 5 (2617 rows), "stuck" = max Q < 5 (10526 rows). "cols" = picture columns (1 col = 3.05 screen px).
Unit h adds `hidden[h] * W9[a, h]` to Q[a]; "centred" columns subtract the mean over the 12 actions (only differences matter).

## 0. Main findings

1. **Only 67 of the 512 units ever fire.** These are exactly the units with 7.weight row L2 > 2 (their L2 is 3.7 to 12.7). The other
   445 units are never active in any of the 13143 decisions: the 434 near-initialisation units and the 11 "mid" units (L2 0.8-1.2).
   Their recorded hidden value is exactly 0, so they add nothing to Q. Their pre-activation is always below 0 (median of the
   per-unit maximum is -1.5; the closest unit, 140, peaks at -0.05) and hardly varies (std 0.37, against 9.8 for the active units).
   They are free slots for new units, but each needs a whole new 7.weight row **and** a new 9.weight column.
2. **The 67 live units form 6 families** (table in section 3 and Appendix A):
   - **B, always on (148, 446).** Activation 35-61. They act as a large, state-dependent bias that pushes R+A+B (+16 to +19
     centred) and R+B (+5).
   - **S, stuck / no progress (9 units).** Active 5-19 in every stuck decision. When Mario runs freely they are near 0; in
     playing mode they switch on only when Mario is blocked, slow or near a pipe. Five of them veto R+A+B (349 at -1.05,
     367 -0.73, 322 -0.38, 432 -0.38, 379 -0.23) and three promote it (137 +0.52, 463 +0.41, 244 +0.28).
   - **R, running (20 core units + 9 action-specific).** Active only in playing mode. They carry the value (Q of about 100)
     and are strongly inter-correlated (0.8-0.99). The action-specific members are 447 (R+A+B -0.53), 429, 20, 230, 227 and 339
     (all veto R+A+B), and 15 (promotes R+A+B, +0.48).
   - **E, enemy / obstacle / air-specific (15 units).** Includes 122 (Goomba 6-22 cols ahead while Mario is on the ground),
     26 (Goomba 6-15 cols, R+A+B veto -0.56), 129/93/189/273/228 (enemy 0-15 cols) and 153 (airborne near pipes and Goombas).
   - **M, start screen and rare units (12 units).**
3. **Stuck behaviour is decided entirely by S, together with B, bias and 129.** Removing S's action-specific part changes
   98.5% of stuck decisions. Inside stuck mode every unit is almost constant: none tells on-ground from airborne or landing
   there (best active-unit AUC 0.72). So stuck mode can be steered as a whole, but cannot alternate press and release from
   the existing features.
4. **9.bias and the shared component.**
   - Centred 9.bias is R+A+B +0.377 and R+B +0.177; all other actions are between -0.11 and +0.03. Setting all biases equal
     changes 12.4% of decisions (14.1% of stuck decisions, 5.7% of playing ones).
   - 90.7% of the energy of 9.weight (live columns) lies in one direction with the same sign for all 12 actions: the value
     part, which never changes a decision.
   - The centred part has one dominant axis: R+A+B (+0.89) against everything else (76% of the activation-weighted variance).
     Units 349, 447, 322, 137, 367 and 429 drive it.
5. **Q gaps (greedy minus second) are tiny in stuck states and large in playing.**
   - Stuck: median 0.05, p90 0.20. Playing: normal running 1.48, ascending 1.66, enemy near 1.06, landed with A held 0.86.
   - So a 0.3 change in one action's Q flips most stuck decisions and about 1% of playing decisions.
6. **The network cannot see whether A is held, and hardly encodes up vs down motion.**
   - Ascending vs descending: best unit AUC 0.63 (448); best conv feature 0.68.
   - "Just landed" vs settled on the ground: best unit 0.68; conv features 0.78, or 0.87 for features that only work at the
     left screen edge.
   - Airborne vs on ground is moderately visible (about 0.7-0.75).
7. **Jump physics in the data.**
   - Jumps that hold A for at most 4 decisions crossed pipe 3 in 0 of 11 cases and pipe 4 in 1 of 9. Holding 7 or more
     crossed in 64% (n 14) and 60% (n 5).
   - Median peak rise is 13 rows when A is held 1 decision, 21 rows for 4 and about 29 rows for 6-7. The pipe-3 top is
     22.4 rows above the ground.
   - In playing mode 28% of jumps release A after 1 decision and another 16% after 2.
8. **First-Goomba deaths.**
   - The network starts its jump at x 241-251 whatever the Goomba is doing (the Goomba is then 28-33 cols ahead). This is
     a location cue: units 447, 37, 20 and 230 relax their R+A+B veto there.
   - In 6 of the 7 deaths at x 305-313, Mario lands short of the Goomba with A still held and keeps holding it, so he cannot
     jump again.
9. **Cleanest handles, checked by offline replay of the first decision that would change** (section 7):
   - **Escape stuck states to the right:** unit 349's column. `W9[2,349] += 0.05` makes R+A greedy in 97.7% of pipe-2-top
     decisions and changes 0.2% of normal running. Alternatively `9.bias[2] += 0.3` gives 64.5% and 0.7%.
   - **Hold A near obstacles:** unit 153, `W9[4,153] += 0.3`. This removes the fatal release in episode 13.
   - **Release A and then jump at the Goomba:** units 122 and 26, `W9[3,122] += 0.15` and `W9[4,26] += 0.8`. The first
     changed decisions become release-then-jump in 4 of the 6 Goomba deaths; 0.3% of all decisions change.
   - **General "hold A in the air":** unit 447's R+A+B veto. It is strong but not selective: +0.25 raises A-holding in the
     early ascent from 71% to 90%, but also makes normal running hold A 68% of the time instead of 37%.

## 1. Data and method

- `trace.npz` of call 0 is the source for recorded hidden values (float16), Q, actions and pictures. State columns come from
  `work/analysis/state/state_000.npz`.
- Conv features and pre-activations of Linear 7 were recomputed for the 13053 rows whose 4 frames are all recorded
  (`u00_cache.py`). The check against the recording gives max |dQ| 4.3e-5 and 100% argmax agreement.
- **Enemy positions** come from my own simple detector (`u02_enemies.py`). It takes the residual of each picture against the
  static background panorama of `state/camlib.py`, masks Mario, and keeps 4-connected blobs that are 3-9 rows by 3-9 cols,
  have grey level 95-150 and are not mostly black or white.
  - I checked it visually on random samples (`img/enem_rand3.png`, `img/enem_ep0.png`). Goombas on open ground are found
    reliably.
  - Some Goombas are missed in front of the hills at x 760-900, and a stomped Goomba or score pop-up is occasionally counted.
  - Only 263 rows have an enemy within 15 cols ahead (the stuck view at x 611 keeps Goombas 50-80 cols away), so enemy
    statistics rest on small samples.
- No training, fitting or search was done. The few "edits" below are single hand-chosen values applied linearly to the
  recorded hidden values (layer 9 is linear), as a measurement of which recorded decisions would change.

## 2. Do the near-initialisation units matter? (question 2)

`u01_overview.py`, `u12_bias_shared.py`, `u22_dead_check.py`

| group | n | 7.weight row L2 | 7.bias | 9.weight column L2 | ever active? |
|---|---|---|---|---|---|
| trained | 67 | 3.7 - 12.7 | mean +0.112 (-0.22 .. +0.48) | median 0.855 | yes; active-fraction median 16.7%, max activation median 34 |
| mid | 11 (149 174 177 209 220 254 319 362 374 482 503) | 0.81 - 1.20 | - | init-like | never (max pre -0.71 .. -8.4) |
| near-init | 434 | 0.55 - 0.8 (init expectation 0.577) | mean -0.0135 | median 0.086 (init 0.088) | never |

- **They produce no action differences at all.** In every recorded decision the per-unit spread and the top1-top2 gap come
  entirely from the 67 live units.
- **The near-init units were trained a little, then died.**
  - Their 7.weight std is 0.0112, against 0.0103 at initialisation.
  - 7.6% of their entries lie outside the initial bound ±0.0179, up to 0.11 in size.
  - Their biases drifted negative (dying ReLU).
- **They stay dead everywhere, including x > 1000** (`u22`). The maximum pre-activation per x region has a median of -1.6 to
  -1.9. About 20 units come within 0.5 of firing (140, 31, 173, 271, 257, ...), so any global 7.bias shift could wake some
  of them unpredictably.
- **Repurposing.** Their pre-activations hardly vary (std 0.37) and carry little information: the best dead-unit AUC for any
  situation pair is at most 0.77. Raising a dead unit's bias therefore gives a near-constant unit, not a detector. A useful
  repurposed unit needs a hand-written 7.weight row and bias, plus a deliberately set 9.weight column. Its present column is
  random init (|w| up to 0.09), which would add about ±0.5 of random action push per 10 units of activation.
- **Cheap detector rows.** A new unit can reuse an existing row as a thresholded copy: `W7[d] = W7[u]`, `b7[d] = b7[u] - t`
  gives `relu(pre_u - t)`. It can also take a difference of two rows, `relu(pre_u - pre_v + c)`.
  - `cache_000.npz` holds the features (float16) and pre-activations, so such a unit can be checked offline:
    `pre_new = feat @ w_row + b`.
  - The conv features that best separate useful situations are listed in `detectors.txt`. Examples:
    - airborne vs on ground in stuck mode: channel 38 at cells (2,0) and (3,0), AUC 0.90 and 0.88; channel 40 at (2,0), AUC 0.12;
    - enemy 5-20 cols ahead in playing mode: c38 (5,5), AUC 0.91.

## 3. Dictionary of the 67 live units (question 1)

### 3.1 Families

Scripts: `u03_dictionary.py` writes `units_dictionary.txt` (full per-unit statistics, 28 situations, 7x7 maps).
`u04_profiles.py` writes `profiles.txt` (statistics within the playing and stuck strata, x profiles, correlations).
`u20_summary_table.py` writes `units_table.txt` (Appendix A). `u21_family_effects.py` gives the family-level numbers.

Family-level effect on decisions (`u21`). "Knock-out" means the family's 9.weight columns are set to their action mean, which
removes only its action-specific part; this is a measurement, not a proposal.

| family | units | playing: RMS centred push | playing: knock-out changes | stuck: RMS centred push | stuck: knock-out changes |
|---|---|---|---|---|---|
| B always-on | 148, 446 | 5.55 | 84.8% | 6.33 | 52.2% |
| S stuck / no progress | 349 322 367 432 379 137 463 244 335 | 1.03 | 16.8% | 6.82 | **98.5%** |
| R running core | 79 92 102 132 162 166 170 179 234 248 267 280 305 310 313 343 389 427 471 480 | 3.39 | 66.2% | 0.03 | 4.4% |
| Ra running, action-specific | 447 429 15 20 230 227 339 411 258 | 5.53 | 57.1% | 0.006 | 0.6% |
| E enemy / obstacle / air | 122 26 129 93 189 153 228 273 89 399 139 159 448 70 181 | 1.38 | 34.6% | 0.16 | 70.1% (gaps are tiny) |
| M start screen / rare | 17 298 397 510 421 370 307 37 213 382 329 486 | 1.72 | 41.1% | 0.13 | 12.1% |

The whole centred Q has an RMS of 2.56 in playing and 0.585 in stuck. Families cancel each other heavily: B pushes R+A+B up by
+16.3 (playing) and +19.1 (stuck), and all other units together push it down by -15.7 and -21.2. **R+A+B's standing is a small
difference of large numbers**, so small relative changes to 148 or 349 move it a lot.

### 3.2 What the families encode

- **B (148, 446): constant-ish value and bias carriers.**
  - Both are active in 100% of rows. 148 has a mean of 36 in playing and 53 in stuck; 446 has 61 and 51.
  - Columns: 148 has R+A+B +0.24 and everything else within ±0.06. 446 has R+A+B +0.12 and R+B +0.08.
  - They are the single largest pro-R+A+B voice everywhere. Any edit to them shifts R+A+B in every state: for 148, a change
    of +0.04 to +0.06 flips half of both the stuck decisions and the normal-running decisions.
- **S: "no progress / pipe in the way".**
  - Active in every stuck row. Means at the pipe-2 top, pipe-3 base and pipe-4 base are 14.0 / 19.4 / 19.0 for 349 and
    8.0 / 16.3 / 20.1 for 463.
  - In playing mode their mean is only about 1-3. They switch on when Mario is blocked (349: 6.7), still (4.7) or moving
    left (7.9), mostly near pipes (x 550-600, 680-760, 850-900). When moving right they are at 1.2, and in normal running 0.25.
  - They are much higher on the ground than in the air while playing (air/ground ratio 0.4-0.5), and they rise at landings
    (322 goes from 0.9 to 3.9).
  - The stuck view has a fixed camera at x 611: 7755 of 10526 stuck rows have the camera at 610-614, with Mario at the left
    screen edge in 75% of them. The S units' variance is centred on grid rows 3.7-4.8 and cols 2.6-3.5, which is where pipe 3
    stands in that view.
  - 379 is the most stuck-specific unit (AUC 0.97 stuck vs playing; 9.6 vs 0.9).
- **R / Ra: running.**
  - Active only in playing mode: 12-23% of rows, means of 10-30, essentially 0 in stuck. They are higher in the air than on
    the ground (ratio 1.1-2.4) and drop when blocked.
  - Variance centre is grid rows 4.5-5.4, cols 2.9-3.6: around Mario and the ground just ahead when Mario runs mid-screen.
  - Core members have small columns (|centred| <= 0.12) but large activations, so together they still matter (knock-out 66%).
  - Action-specific members:
    - **447**: R+A+B -0.53. Active 19 in early ascent, 11.7 on the ground, 2.5 when blocked. It is the largest
      contributor against holding A in the air.
    - **429**: air-biased (18.6 ascending, 7.0 on the ground) and enemy-sensitive. R+A+B -0.22, R+B -0.18, R+A +0.11.
    - **15**: R+A+B +0.48, the main running promoter of R+A+B. 18.9 in x 200-330.
    - **20 / 230 / 227 / 339**: R+A+B -0.31 / -0.23 / -0.28 / -0.12. 227 favours R+A (+0.37); 339 favours R+B (+0.16).
- **E: enemy / obstacle / air** (`u11_enemy_tuning.py`, `u17_goomba1.py`, `u16_handles.py`).
  - **122.** Goomba 6-22 cols ahead while Mario is on the ground (x 200-330: 21 at 6-9 cols, 34 at 12-15, 10 at 22-27, 0 at
    35+). It is 0 before Mario lands and 15-36 after landing in front of the first Goomba. 21% of its total activation falls
    in the 60 playing rows "A held, on ground, enemy within 25 cols". Its column is neutral on R+B vs R+A+B (-0.001).
  - **26.** Goomba 6-15 cols (12-24 there, about 0 elsewhere; active in 0.9% of rows). Column: R+A+B -0.56, L+A +0.14,
    R+A +0.12, A +0.10. It steers towards jumping in place or to the left.
  - **129.** Active in 88% of rows at about 2-3; rises to 9-12 with an enemy at 0-12 cols, in both modes. Column:
    R+A+B -0.13, L+A+B +0.08. It is the only Goomba-aware unit in stuck mode, together with 93.
  - **93 / 189 / 273 / 228.** Enemy at 0-15 cols, mostly while airborne; their variance sits in the upper screen (rows
    1.9-3.8). Columns: 93 and 273 promote R+A+B (+0.19, +0.17); 189 promotes L+A+B and L+A.
  - **153.** Airborne near obstacles. Early ascent 5.9 against 3.0 elsewhere in playing; 15-21 during the pipe-3 approach
    jumps; 0 in stuck. Column: R+A +0.21, R+B -0.13.
  - **448.** The most ascent-selective unit (4.6 against 2.1; AUC 0.63 ascending vs descending). Its R+A+B - R+B is +0.28.
  - **89.** Pipes 2-4 approach, airborne. R+A -0.20, R+B +0.13.
  - **399.** Rare; R+A -0.62, noop +0.22.
  - **181.** Open ground at x 200-300 and 1000-1300; suppressed by enemies (ratio 0.18) and by stuck states.
- **M: start screen and rare units.**
  - 17, 298, 397, 510, 421, 37, 370 and 307 are active almost only at x < 100 (camera at 0). Columns: 17 (R+A+B -0.73,
    up/noop/L+B +0.2), 37 (R+A+B -0.61), 382 (R+A+B -0.73, L+A+B +0.38).
  - 329 is active on the pipe-2 area (R+A+B -0.30).
  - 486 is active in 52% of rows at a low level.

### 3.3 Where they look (7x7 grid)

Cell (r, c) sees picture rows 8r..8r+35 and cols 8c..8c+35. Mario is at grid col 2-3 while running, at col 0 at the stuck
left edge, and his feet are at grid rows 5-6.

- Most live units have their variance-share centre at rows 4-5 and cols 3-3.5: the lower middle of the screen (Mario and
  the ground ahead).
- S units: rows 3.7-4.8, cols 2.6-3.5, i.e. pipe 3 in the stuck view.
- Upper-screen units: 93 (row 1.9), 329 (2.2), 273 (2.4), 189 (2.6), 486 (2.7), 129 / 122 / 510 (2.9).
- Left-shifted units: 139 (col 2.1), 448 (2.2), 17 / 89 / 258 (2.3). Right-shifted: 307 (col 5.1).
- The maps are dominated by the stuck-vs-running contrast because 80% of the rows are stuck. Full 7x7 variance-share and
  "mean contribution when active" maps are in `units_dictionary.txt`; `img/maps_key.png` overlays 16 key units on the frame
  where each is most active.

## 4. 9.bias and the shared (value-like) component (question 4)

`u12_bias_shared.py`

- **9.bias** (raw / centred):

  | | noop | R | R+A | R+B | R+A+B | A | L | L+A | L+B | L+A+B | down | up |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | raw | +.067 | +.127 | +.178 | +.323 | +.523 | +.043 | +.053 | +.063 | +.143 | +.032 | +.121 | +.073 |
  | centred | -.079 | -.018 | +.032 | +.177 | +.377 | -.102 | -.092 | -.082 | -.003 | -.114 | -.024 | -.072 |

  Its RMS (0.137) is small next to the unit contributions in playing mode (RMS 2.6) but about a quarter of the stuck-mode
  centred-Q RMS (0.585).
  - Knock-out (all biases set equal): 12.4% of decisions change, 14.1% of stuck and 5.7% of playing. The main changes are
    up→A (772), A→L+A+B (349), R+A→A (102) and R+A+B→A (87).
  - Because playing gaps are large and stuck gaps tiny, **a bias change of 0.3 or less acts almost only in stuck states.**
    For example `9.bias[R+A] += 0.3` changes 64.5% of pipe-2-top decisions but only 0.7% of normal running (replay R9).
- **Shared component.**
  - Singular values of the 12 x 67 live part of 9.weight are 9.87, 2.65, 1.17, 0.94, ... The first one holds 90.7% of the
    energy, and its vector has the same sign for every action (-0.25 .. -0.39).
  - The action rows of 9.weight correlate 0.73-0.96 (median 0.956).
  - This part sets the Q level (mean over actions: median 80 in playing, -0.9 in stuck) and never affects decisions.
    Adding the same amount to all 12 entries of a column, or to all 12 biases, changes nothing.
- **Centred structure**, weighted by each unit's activation std:
  - axis 0 (76%): R+A+B +0.89, R+B +0.23, everything else -0.08..-0.23. Units 349 (-), 447 (-), 322 (-), 137 (+), 367 (-), 429 (-).
  - axis 1 (10%): R+A +0.56 / R+B -0.65 (plus R+A+B +0.27, L+A +0.27). Units 132, 429 (+); 230, 339, 267 (-).
  - axis 2 (7%): R+A -0.72 against L+A+B +0.42 / L+A +0.34.
- **Mean centred Q:**
  - Playing: R+B +1.24, R+A+B +0.91, noop +0.71, up +0.61, L+A+B -2.65.
  - Stuck: A +0.43, L+A+B +0.43, up +0.35, R+A +0.09, R+B -0.36, R+A+B -1.68.

## 5. Decision sensitivity (question 3)

`u05_sensitivity.py` writes `sensitivity.txt` (all 12 actions, percentiles, win@D). `u19_flip_thresholds.py` writes
`flip_thresholds.txt`. `u06_events.py` writes `events.txt`.

### 5.1 Gaps by situation

"win@D" is the share of decisions in the set where the action would be greedy if its Q alone rose by D (this includes
decisions where it is already greedy).

| situation | n | top1-top2 gap: median (p10, p90) | greedy mix | a_pref median | R+B win@0.3 / @1 / @3 | R+A+B win@0.3 / @1 / @3 | R+A win@0.3 / @1 |
|---|---|---|---|---|---|---|---|
| normal running (q>50, ground, moving) | 559 | 1.48 (0.23, 5.23) | R+B 56%, R+A+B 30%, noop 5% | -0.79 | 61 / 72 / 84% | 32 / 41 / 58% | 3 / 6% |
| playing, on ground | 842 | 1.03 (0.11, 4.80) | R+B 42%, R+A+B 30%, noop 8% | -0.20 | 48 / 60 / 82% | 32 / 40 / 57% | 4 / 11% |
| playing, ascending | 979 | 1.66 (0.15, 12.8) | R+A+B 43%, R+A 19%, noop 13%, R+B 12% | +1.41 | 15 / 22 / 46% | 45 / 51 / 61% | 20 / 27% |
| playing, descending or apex | 754 | 0.75 (0.10, 4.72) | R+A+B 33%, R+B 26%, noop 18% | -0.01 | 31 / 45 / 73% | 37 / 42 / 58% | 9 / 15% |
| playing, near pipe base or blocked | 184 | 0.39 (0.05, 2.37) | R+A+B 30%, A 26%, L+A+B 18% | +0.62 | 17 / 32 / 73% | 33 / 40 / 58% | 10 / 28% |
| playing, enemy <= 15 cols ahead | 231 | 1.06 (0.15, 9.78) | R+A+B 40%, noop 23%, R+A 13% | +0.89 | 10 / 20 / 50% | 42 / 52 / 70% | 14 / 21% |
| playing, ground and A held before (landed) | 294 | 0.86 (0.09, 7.83) | R+A+B 49%, A 16%, R+B 11% | +0.92 | 14 / 32 / 64% | 51 / 58 / 76% | 7 / 19% |
| stuck, all | 10526 | 0.05 (0.006, 0.20) | L+A+B 48%, A 37%, up 8% | +0.10 | 6 / 71 / 99% | 2 / 12 / 84% | 50 / 94% |
| stuck, pipe-2 top (x 600-640) | 7629 | 0.04 (0.005, 0.16) | L+A+B 57%, A 31%, up 11% | +0.06 | 7 / 74 / 100% | 0 / 5 / 84% | 65 / 100% |
| stuck, pipe-3 base (x 690-736) | 261 | 0.27 (0.08, 0.59) | R+A 62%, L+A+B 31% | +0.31 | 8 / 48 / 88% | 2 / 5 / 38% | 74 / 89% |
| stuck, pipe-4 base (x 860-912) | 96 | 0.25 (0.05, 0.91) | L+A+B 44%, A 39% | +0.33 | 4 / 12 / 70% | 6 / 15 / 24% | 24 / 52% |

### 5.2 Weight changes: δ = gap / activation

For a single weight W9[a,h], a row flips when δ > (Q[greedy] - Q[a]) / hidden[h]. Median δ (with the 90th percentile in brackets):

| unit → action | pipe-2 top | pipe-3 base | early ascent | normal running |
|---|---|---|---|---|
| 349 → R+A | 0.017 (0.035) | 0.000 (0.056) | inactive (64%) | inactive (92%) |
| 349 → R+B | 0.056 (0.087) | 0.055 (0.142) | inactive | 0 (already greedy) / inactive |
| 349 → R+A+B | 0.155 (0.228) | 0.224 (0.411) | inactive | inactive |
| 148 → R+A+B | 0.040 (0.060) | 0.070 (0.175) | 0.040 (0.47) | 0.058 (0.30) |
| 447 → R+A+B | inactive | inactive | 0.071 (0.75) | 0.136 (0.64) |
| 153 → R+A+B | inactive | inactive | 0.80 (inactive in 29%) | 2.3 (inactive in 34%) |
| 122 → R+B, in "ground, A held, enemy <= 25" | - | - | - | 25th percentile 0.26 (inactive in 63%) |

### 5.3 Event-aligned numbers

- **After a jump start (158 playing jumps):** the greedy action holds A in 74% / 74% / 64% / 69% / 64% of decisions at
  offsets +1 to +5, and 47% at +6.
- **After a landing (207 playing landings):** the greedy action holds A in 59% at the landing and 61% one decision later. In
  those cases no jump can start in the next decision.
- **In stuck mode (442 jump starts, 443 landings):** every unit stays flat across the event (changes of 0.1-0.7). The
  network does not see the event at all.

## 6. Handles for the four behaviours (question 5)

`u16_handles.py` writes `handles.txt`. Also used: `u07_decomp.py` (Q[a] - Q[b] split into unit contributions), `u10_jumps.py`,
`u14_stuck_states.py`, `u17_goomba1.py`, `u18_early_jump.py`.

### 6.1 Hold A during an ascent

- **Who decides now.** Q[R+A+B] - Q[R+B] over the 3 decisions after a playing jump start:
  - "release" rows (133): -3.63, made of 447 -10.1, 148 +7.5, 102 -4.3, 132 +4.0, 339 -3.9, 230 -3.4, 446 +2.8, 79 +2.7,
    20 -2.6, 37 -2.5, 15 +2.2.
  - "hold" rows (328): +3.42. 447 is -8.0 there; 15 is +3.1.
  - The extra release pressure comes from 447 (-2.1 more), 339, 230 and 37.
  - In episode 13 the fatal noop right after the jump start at x 668 (row 5707) was driven by 447 (-12.4 against R+A+B vs
    noop; its activation jumped from 7.5 to 20.1) and 429 (-3.8).
- **Candidate units** (selectivity = activation in early ascent / activation on ground or descending, playing):
  - 448: 1.93, already +0.28 for R+A+B over R+B.
  - 228: 1.92. 153: 1.80. 273: 1.72.
  - 429: 1.71, act 18.7. 15: 1.65, act 8.6.
  - None is cleanly "ascending only": ascending and descending look alike to the network.
- **Cleanest handle: 153.** It is 0 in stuck mode and fires hardest in exactly the jumps that matter (pipe-3/4 approach and
  Goomba jumps). Replay R6: `W9[4,153] += 0.3` turns episode 13's release (row 5707, noop) and its step 77 (A) into R+A+B.
  It changes 5.8% of early-ascent, 7.1% of playing-ground and 3.8% of normal-running decisions.
- **Strongest but unselective: 447.** Replay R3: `W9[4,447] += 0.25` raises early-ascent A-holding from 71% to 90%, but also
  changes 37% of normal running (R+B→R+A+B) and makes descents hold A 84% of the time instead of 50%. This brings back the
  "A held at landing" failure.

### 6.2 Release A right after landing

- **The problem is partial observability.** "On ground with A held" looks the same as "on ground with A released", and no
  live unit encodes a landing transient (best AUC 0.68).
- **In playing mode the release mainly matters near Goombas and pipes.** The best handle is **122**: 6.4 in "landed with A
  held, enemy <= 25 cols" against 0.49 in can-jump and early-ascent rows; about 0 in stuck mode, 0.34 in normal running;
  neutral column.
- **Release then press needs two different states.** The Goomba distance provides them, shrinking 2-4 cols per decision:
  - 122 covers 6-22 cols (peak 12-15), so it can push the release (R+B).
  - 26 covers 6-15 cols and currently vetoes R+A+B (-0.56). Turned into a promoter, it presses the jump.
  - Replay R7 (`W9[3,122] += 0.15`, `W9[4,26] += 0.8`) changes only 0.3% of all decisions. The first changed decisions in
    the 6 first-Goomba deaths:
    - ep 0: s44 R+A+B→R+B (landing, x 271), then s45 L+A→R+A+B and s46 L+A→R+A+B;
    - ep 7: s30 R+A+B→R+B, s31 R+A+B (jump with A released);
    - ep 11: s35 R+A+B→R+B, then s36 R+A;
    - ep 16: s46 and s47 →R+B, then s48 R+A+B;
    - ep 8 and ep 27: no release (needs a larger δ; R+A+B leads R+B by 3.8 and 3.1 there, with 122 at 20-30).
- **S units are a weaker handle here.** They also rise at landings in playing mode (349 is 5.0 against 1.0) and 349 already
  pushes R+B over R+A+B by +0.87. But they are much larger in stuck mode, so an S-based release edit is really a stuck edit.

### 6.3 Escape a stuck state by going right

- **Sub-states** (`u14`):

  | sub-state | rows | greedy | median gap R+A / R+B / R+A+B |
  |---|---|---|---|
  | pipe-2 top at the left edge | 7479 | L+A+B 57%, A 31%, up 11%, R+A 1% | 0.23 / 0.78 / 2.17 |
  | ground between pipes 2-3 | 239 | L+A+B 50%, R+A 28% | - |
  | pipe-3 base | 241 | R+A 62%, L+A+B 31% | R+A+B 4.07 |
  | pipe-4 base | 96 | L+A+B 44%, A 39% | - |

- **The loop.** At the pipe-2 top nothing moves right. At the pipe-3 base Mario walks right holding A and waits for a random
  release, then L+A+B carries him back onto pipe 2.
- **How episode 17 escaped** (rows 7976-8003, after 118 stuck decisions):
  - It walked right with R+A.
  - A random L released A at x 696. The greedy action was then R+B (gap 0.13), then R+A+B.
  - It held A for 7 or more decisions and cleared pipe 3; Q returned to 70-94.
- **Handle: 349's column** (selectivity 6.1, 96.8% of its activation falls in stuck rows; 13.6 / 19 in stuck, 0.25 in normal
  running):
  - R2, `W9[2,349] += 0.05`: R+A becomes greedy in 97.7% of pipe-2-top decisions, 60% between pipes, 27% at the pipe-3
    base and 41% at the pipe-4 base. Collateral: 4.3% of playing-ground and 0.2% of normal-running decisions.
  - R5, `W9[3,349] += 0.10`: R+B in 96% (pipe-2 top) and 77% (pipe-3 base). It removes A almost entirely in stuck mode
    (holds A falls from 89% to 4%), so no jump would start there.
  - R1, `W9[4,349] += 0.15`: R+A+B in 45% of pipe-2-top decisions.
  - R9, bias only (`9.bias[2] += 0.3`): 64.5% (pipe-2 top), 10.8% (pipe-3 base), 0.7% (normal running).
- **The catch.** Inside stuck mode no live unit distinguishes ground from air, so the release-then-hold rhythm cannot come
  from S. The simplest working rhythm is the one seen in episode 17: walk right holding A, let random actions release A,
  and keep R+A or R+A+B on top afterwards so the jump is a full one.
  - A near-tie between R+B and R+A+B would instead give frequent releases, but cut every ascent short (hops of 1-3
    decisions, which never clear a 4-tile pipe).
  - Ground and air in stuck mode can be separated by conv features (channel 38 at (2,0) and (3,0) etc., AUC about 0.9, but
    only at the left edge). That needs a new unit.

### 6.4 Jump over an approaching Goomba

- **The network already wants to jump when a Goomba is close:** on the ground with the Goomba 4-22 cols ahead, R+A+B is
  greedy 64-83% of the time.
- **The failures come from two things:**
  - a location-cued early jump at x 241-251 that lands short. The jump trigger is the drop in the R+A+B vetoes of 447 (+4.0),
    37 (+3.4), 20 (+2.6) and 230 (+2.3) between 35-50 and 27-35 cols;
  - A still held after that landing. 6 of the 7 first-Goomba deaths happen this way.
- **Handles:**
  - 122 (release, 6-22 cols, on ground);
  - 26 (jump, 6-15 cols; flip its R+A+B veto);
  - 129 and 93 (0-12 cols, active in both modes). In stuck mode they are the only enemy signal: 129 rises from 2.4 with no
    enemy to about 9 with an enemy within 12 cols, 93 from 1.0 to 6-7.
- **Replays:** R4 (only removing 26's veto) changes 0.1% of decisions. R7, above, is the combined release-then-jump design.
- **Delaying the early jump** would need a reduced R+A+B push at 27-35 cols. The units involved (447, 37, 20, 230) are
  general running units, so there is no clean handle for that.

## 7. Candidate edits (proposals, not tested in the game)

All are single weights in `9.weight` (row = action id, column = unit). Replay numbers count only the first recorded decision
that would change; after that the game diverges, so they say nothing about scores. Full output is in `replay.txt`
(`u15_replay.py`).

| id | edit | stuck pipe-2 top | stuck pipe-3 base | early ascent | normal running | other notes |
|---|---|---|---|---|---|---|
| R2 | W9[2,349] += 0.05 | 97.7% → R+A | 27% | 0% | 0.2% | playing ground 4.3% |
| R9 | 9.bias[2] += 0.3 | 64.5% → R+A | 10.8% | 2.0% | 0.7% | playing ground 1.1% |
| R1 | W9[4,349] += 0.15 | 45% → R+A+B | 26% | 1% | 0.4% | |
| R5 | W9[3,349] += 0.10 | 95.7% → R+B (holds A 89%→4%) | 77% | 0.8% | 0.5% | kills stuck jumps |
| R6 | W9[4,153] += 0.3 | 0 | 0 | 5.8% | 3.8% | fixes ep 13 release; enemy-near 9.3% |
| R7 | W9[3,122] += 0.15; W9[4,26] += 0.8 | 0 | 0 | 0.5% | 1.1% | release then jump in 4/6 Goomba deaths; 0.3% overall |
| R8 | W9[4,448] += 0.3 | 0 | 0 | 5.5% | 6.6% | mostly R+B→R+A+B while running |
| R3 | W9[4,447] += 0.25 | 0 | 0 | 31.9% (holds A 71%→90%) | 36.7% | descending holds A 50%→84%: risky |
| R4 | W9[4,26] += 0.56 | 0 | 0 | 0.3% | 0.2% | 0.1% overall |

Suggested combination to test first, by mechanism: R2 or R9 (move right in stuck mode) + R6 (hold A near obstacles) + R7
(release then jump at Goombas). These three touch disjoint units and different situations. R2 or R9 changes stuck decisions
almost exclusively; R6 and R7 act in playing mode only (153, 122 and 26 are 0 in stuck mode).

## 8. Caveats

- Everything comes from one call (30 games), and 80% of its rows are the stuck view at x 611. Playing-mode statistics rest
  on 2617 rows, and enemy statistics on a few dozen to a few hundred rows.
- Unit labels are correlational. 122 and 26 were seen only around the first Goomba and the x 760-800 Goombas. 153 and 448
  are only partly selective.
- My enemy detector is approximate (section 1). The state-table caveats apply as well: landing frames, the left edge, hills.
- The replays only see the first change. After an edit Mario reaches states that never occur in call 0 (for example walking
  right off pipe 2 with A held, into the bouncing Goomba), and nothing here predicts what the network does there.
- Changing 7.weight or 7.bias of live units changes many decisions at once: every live unit feeds several actions with
  activations of 10-60. Waking dead units by a global bias shift is unpredictable (about 20 are within 0.5 of firing).

## 9. Scripts and outputs (all in `work/analysis/units/`)

| script | what it does | output |
|---|---|---|
| `u00_cache.py [CALL]` | conv features and Linear-7 pre-activations for rows with a full stack; exactness check | `cache_000.npz` (109 MB, regenerable in 2 s) |
| `u01_overview.py` | weight norms vs init, dead units, family-level contribution shares | `unit_groups.npz` |
| `u02_enemies.py`, `u02b_check_enemies.py` | moving-object (Goomba) detector from background residuals; visual check | `enemies_000.npz`, `img/enem_*.png` |
| `u03_dictionary.py` | per-unit statistics over 28 situations, 7x7 spatial maps, centred columns | `units_dictionary.txt`, `dictionary.npz` |
| `u04_profiles.py` | profiles within playing / stuck strata, x profiles, correlations | `profiles.txt`, `profiles.npz` |
| `u05_sensitivity.py` | gap distributions and win@D by situation | `sensitivity.txt` |
| `u06_events.py` | jump-start and landing aligned activity, A-holding | `events.txt`, `events.npz` |
| `u07_decomp.py A B rows... / set NAME` | split Q[a] - Q[b] into unit contributions | stdout |
| `u08_detectors.py` | AUC of every unit's pre-activation (including dead ones) and every conv feature for situation pairs | `detectors.txt`, `detectors.npz` |
| `u09_camera.py` | stuck view = fixed camera at about 611; S activity by camera | stdout |
| `u10_jumps.py` | A-hold length, peak rise, pipe crossing | stdout |
| `u11_enemy_tuning.py`, `u17_goomba1.py`, `u18_early_jump.py` | enemy-distance tuning; first-Goomba analysis | stdout |
| `u12_bias_shared.py` | 9.bias, SVD of 9.weight, value / advantage split, dead-unit margins | stdout |
| `u13_maps.py NAME U...` | variance-share maps over frames | `img/maps_key.png` |
| `u14_stuck_states.py` | stuck sub-states: actions, gaps, unit activations | stdout |
| `u15_replay.py` | offline replay of the 9 hand-designed edits | `replay.txt` |
| `u16_handles.py` | handle selectivity tables | `handles.txt` |
| `u19_flip_thresholds.py` | δ = gap / activation percentiles | `flip_thresholds.txt` |
| `u20_summary_table.py` | one line per unit (Appendix A) | `units_table.txt` |
| `u21_family_effects.py` | family RMS and knock-out measurement | stdout |
| `u22_dead_check.py` | dead units by x region | stdout |
| `u_rows.py`, `u_show.py` | print decisions with state, enemy and unit columns; render frames | stdout, `img/` |

Run as `cd <packet> && <python> work/analysis/units/<script>.py`. Run `u00`, `u01`, `u02` and
`u03` first; the others read their outputs.

## Appendix A: one line per live unit

Columns: act% = share of all rows with activation > 0. Air/ground and enemy ratios are (mean + 0.3) / (mean + 0.3) in playing
rows; "enemy" means an enemy within 15 cols ahead, compared with no enemy within 25 cols. Peak x bins are playing rows where
the unit's mean exceeds twice its playing mean. Var centre is the grid (row, col) centre of the positive variance share.
Families: B always-on, S stuck, Ra running action-specific, R running core, E enemy / obstacle / air, M start screen / rare.

| unit | fam | act% | mean playing | mean stuck | air/ground (playing) | enemy<=15 / none<=25 (playing) | peak x bins (playing, > 2x unit mean) | var centre (row,col) | W9 centred: top + / top - |
|---|---|---|---|---|---|---|---|---|---|
| 148 | B | 100.0 | 36.10 | 52.84 | 1.06 | 1.07 | - | (4.1,3.4) | R+A+B +0.24 R+B +0.02 / L+A+B -0.06 L -0.04 |
| 446 | B | 100.0 | 60.88 | 51.28 | 1.04 | 0.99 | - | (4.5,3.6) | R+A+B +0.12 R+B +0.08 / L+A -0.05 L+A+B -0.05 |
| 137 | S | 85.3 | 1.82 | 10.56 | 0.45 | 0.55 | 550-600 680-720 720-760 850-900 1300-4000 | (4.7,3.4) | R+A+B +0.52 R+B +0.15 / L+A+B -0.14 L+A -0.12 |
| 244 | S | 83.1 | 2.54 | 5.53 | 0.46 | 1.33 | 0-100 680-720 800-850 850-900 | (4.4,3.3) | R+A+B +0.28 R+B +0.16 / L+A+B -0.11 L+A -0.09 |
| 322 | S | 84.9 | 2.24 | 14.81 | 0.52 | 1.70 | 550-600 640-680 680-720 850-900 | (3.8,3.5) | L+A+B +0.16 L+A +0.14 / R+A+B -0.38 R+B -0.25 |
| 335 | S | 85.5 | 2.68 | 3.00 | 0.47 | 1.18 | 0-100 550-600 640-680 | (4.5,3.5) | R+A+B +0.16 R+A +0.04 / L+A+B -0.04 L+B -0.04 |
| 349 | S | 84.0 | 1.81 | 13.61 | 0.40 | 0.61 | 550-600 680-720 720-760 850-900 | (3.8,3.3) | L+A+B +0.24 L+A +0.17 / R+A+B -1.05 R+B -0.18 |
| 367 | S | 82.9 | 0.85 | 7.91 | 0.45 | 0.41 | 550-600 680-720 720-760 850-900 | (3.9,3.2) | L+A +0.14 L +0.13 / R+A+B -0.73 R+B -0.13 |
| 379 | S | 83.0 | 0.88 | 9.63 | 0.84 | 1.70 | 680-720 720-760 850-900 | (3.7,3.5) | L+A+B +0.08 L+A +0.07 / R+A+B -0.23 R+B -0.06 |
| 432 | S | 87.9 | 1.96 | 10.84 | 0.39 | 0.69 | 550-600 800-850 850-900 | (3.7,2.6) | L+A+B +0.17 L +0.12 / R+A+B -0.38 R+A -0.13 |
| 463 | S | 85.8 | 2.02 | 9.04 | 0.42 | 0.83 | 550-600 680-720 850-900 | (4.8,2.8) | R+A+B +0.41 R+B +0.09 / L+A+B -0.11 L+A -0.07 |
| 15 | Ra | 11.5 | 6.59 | 0.00 | 1.89 | 1.86 | 250-300 300-350 | (5.0,3.1) | R+A+B +0.48 R+B +0.13 / L+A+B -0.13 noop -0.10 |
| 20 | Ra | 13.1 | 8.97 | 0.00 | 1.58 | 1.02 | 100-200 300-350 760-800 | (5.4,3.2) | R+A +0.16 L+A +0.12 / R+A+B -0.31 noop -0.06 |
| 227 | Ra | 13.5 | 5.69 | 0.00 | 1.35 | 1.28 | 760-800 800-850 900-1000 | (5.2,3.6) | R+A +0.37 up +0.05 / R+A+B -0.28 R+B -0.17 |
| 230 | Ra | 15.5 | 11.82 | 0.00 | 1.09 | 1.02 | 760-800 | (5.3,3.3) | L+A+B +0.08 down +0.08 / R+A+B -0.23 R+A -0.20 |
| 258 | Ra | 13.3 | 4.84 | 0.00 | 1.92 | 1.32 | 250-300 300-350 | (4.8,2.3) | R+A+B +0.07 L+A+B +0.07 / L+A -0.08 R+B -0.07 |
| 339 | Ra | 13.5 | 9.57 | 0.01 | 1.34 | 0.65 | 300-350 350-400 1300-4000 | (4.4,3.3) | R+B +0.16 R +0.05 / R+A+B -0.12 R+A -0.11 |
| 411 | Ra | 16.1 | 6.10 | 0.10 | 1.12 | 0.80 | 250-300 300-350 350-400 | (3.4,3.1) | L+A+B +0.03 L+A +0.03 / R+A+B -0.16 R+B -0.01 |
| 429 | Ra | 12.8 | 13.69 | 0.00 | 2.36 | 1.93 | 250-300 300-350 350-400 | (4.9,2.9) | L+A +0.12 R+A +0.11 / R+A+B -0.22 R+B -0.18 |
| 447 | Ra | 16.7 | 16.24 | 0.00 | 1.57 | 1.46 | 300-350 350-400 | (5.0,2.9) | noop +0.09 A +0.08 / R+A+B -0.53 R+B -0.06 |
| 79 | R | 18.2 | 20.12 | 0.01 | 1.35 | 1.07 | - | (5.1,3.2) | L+A +0.10 R+A +0.02 / R+B -0.10 R -0.03 |
| 92 | R | 17.4 | 18.84 | 0.00 | 1.30 | 1.00 | - | (5.2,3.1) | L+A+B +0.06 L+B +0.04 / down -0.05 L+A -0.04 |
| 102 | R | 18.1 | 24.53 | 0.02 | 1.12 | 1.16 | - | (4.7,3.5) | R+B +0.09 R+A +0.04 / R+A+B -0.06 up -0.04 |
| 132 | R | 17.2 | 17.15 | 0.00 | 1.20 | 0.72 | - | (4.8,3.1) | L+A +0.08 R+A+B +0.07 / R+B -0.12 R -0.07 |
| 162 | R | 17.4 | 10.66 | 0.00 | 1.67 | 1.24 | 300-350 350-400 | (4.8,3.4) | L+A+B +0.11 L+B +0.04 / R+B -0.08 R+A+B -0.07 |
| 166 | R | 17.6 | 16.39 | 0.01 | 1.29 | 0.96 | - | (4.9,3.3) | R+A+B +0.12 R+B +0.07 / L+A+B -0.06 L -0.06 |
| 170 | R | 18.1 | 19.49 | 0.01 | 1.26 | 1.36 | - | (4.9,3.2) | L +0.06 L+A +0.05 / R+A -0.10 up -0.03 |
| 179 | R | 18.1 | 20.08 | 0.01 | 1.28 | 1.05 | 300-350 | (4.9,3.3) | R+A+B +0.02 R+B +0.02 / noop -0.04 up -0.03 |
| 234 | R | 18.0 | 20.02 | 0.01 | 1.24 | 0.95 | - | (5.0,3.1) | R+A+B +0.10 noop +0.03 / L+B -0.04 L+A+B -0.03 |
| 248 | R | 17.8 | 17.99 | 0.01 | 1.31 | 0.90 | 300-350 | (4.9,3.1) | down +0.04 L+B +0.02 / A -0.04 L+A+B -0.03 |
| 267 | R | 22.3 | 29.78 | 0.26 | 1.06 | 0.84 | - | (4.5,3.4) | R+B +0.06 L+A+B +0.03 / R+A -0.11 up -0.02 |
| 280 | R | 18.6 | 22.86 | 0.01 | 1.22 | 1.24 | - | (4.8,3.4) | up +0.04 noop +0.04 / R+A -0.05 L+A -0.03 |
| 305 | R | 16.6 | 12.08 | 0.00 | 1.29 | 0.89 | 760-800 | (4.5,2.9) | R+A+B +0.09 L +0.05 / R+B -0.06 up -0.04 |
| 310 | R | 16.9 | 17.06 | 0.00 | 1.32 | 0.91 | 300-350 | (5.1,3.1) | noop +0.05 R+A+B +0.04 / R+A -0.07 R+B -0.02 |
| 313 | R | 22.3 | 22.61 | 0.30 | 1.16 | 1.02 | - | (4.9,3.3) | R+A+B +0.06 up +0.04 / L+A+B -0.12 L+A -0.05 |
| 343 | R | 21.9 | 10.45 | 0.03 | 1.43 | 0.85 | 300-350 350-400 | (4.8,3.1) | R+A+B +0.13 A +0.03 / R -0.07 L+A+B -0.05 |
| 389 | R | 17.8 | 18.09 | 0.01 | 1.26 | 1.01 | 300-350 | (4.9,3.3) | R+A +0.04 noop +0.04 / L+A+B -0.09 L+B -0.03 |
| 427 | R | 18.0 | 12.92 | 0.01 | 1.59 | 1.08 | 300-350 350-400 | (4.5,3.4) | L+A+B +0.08 L+A +0.05 / R+B -0.06 R -0.05 |
| 471 | R | 22.6 | 23.03 | 0.56 | 1.19 | 1.03 | - | (4.8,3.2) | R+A+B +0.09 R+A +0.04 / L+A -0.05 L+A+B -0.04 |
| 480 | R | 18.3 | 20.85 | 0.01 | 1.26 | 1.00 | - | (5.0,3.3) | L+B +0.05 L+A +0.03 / R+A+B -0.04 noop -0.03 |
| 26 | E | 0.9 | 0.26 | 0.00 | 0.84 | 2.84 | 250-300 640-680 1000-1300 1300-4000 | (4.0,3.9) | L+A +0.14 R+A +0.12 / R+A+B -0.56 R+B -0.17 |
| 70 | E | 9.3 | 3.65 | 0.00 | 1.83 | 0.87 | 250-300 300-350 400-450 500-550 | (3.4,3.5) | R+A +0.19 L+A+B +0.11 / R+A+B -0.39 R+B -0.16 |
| 89 | E | 9.6 | 4.14 | 0.00 | 1.94 | 1.80 | 600-640 640-680 760-800 800-850 | (4.2,2.3) | R+B +0.13 up +0.03 / R+A -0.20 L+B -0.04 |
| 93 | E | 23.9 | 3.68 | 0.44 | 1.94 | 2.25 | 300-350 350-400 500-550 640-680 850-900 1300-4000 | (1.9,2.9) | R+A+B +0.19 R+B +0.08 / L+A -0.08 L+A+B -0.05 |
| 122 | E | 1.6 | 0.68 | 0.00 | 0.82 | 3.20 | 250-300 760-800 | (2.9,2.8) | L+A +0.11 L+A+B +0.06 / A -0.07 up -0.07 |
| 129 | E | 88.0 | 3.04 | 2.64 | 1.84 | 3.89 | 300-350 350-400 600-640 640-680 1300-4000 | (2.9,3.4) | L+A+B +0.08 L +0.06 / R+A+B -0.13 R+A -0.09 |
| 139 | E | 1.2 | 0.19 | 0.01 | 1.03 | 1.13 | 200-250 250-300 300-350 1000-1300 | (3.5,2.1) | L+A+B +0.12 up +0.10 / R+A -0.18 R+A+B -0.12 |
| 153 | E | 8.8 | 3.56 | 0.00 | 1.32 | 2.07 | 250-300 640-680 680-720 800-850 | (3.2,3.2) | R+A +0.21 A +0.05 / R+B -0.13 R+A+B -0.07 |
| 159 | E | 0.4 | 0.14 | 0.00 | 1.41 | 0.62 | 400-450 | (3.7,3.3) | R+A +0.24 L+A+B +0.16 / R+A+B -0.51 R+B -0.30 |
| 181 | E | 12.3 | 7.63 | 0.02 | 0.62 | 0.18 | 200-250 250-300 1000-1300 | (3.9,3.7) | R+A +0.07 R +0.04 / R+A+B -0.06 L+A -0.03 |
| 189 | E | 10.1 | 3.65 | 0.02 | 1.22 | 1.83 | 250-300 300-350 500-550 680-720 1000-1300 1300-4000 | (2.6,3.6) | L+A+B +0.17 L+A +0.16 / R+A -0.19 R+A+B -0.17 |
| 228 | E | 6.8 | 3.45 | 0.01 | 2.22 | 2.07 | 250-300 300-350 350-400 1300-4000 | (3.8,3.1) | R+A +0.10 L+B +0.03 / R+A+B -0.09 R+B -0.08 |
| 273 | E | 13.9 | 4.49 | 0.10 | 2.44 | 1.59 | 300-350 350-400 400-450 1300-4000 | (2.4,2.8) | R+A+B +0.17 R+A +0.04 / L+A+B -0.10 up -0.04 |
| 399 | E | 3.9 | 0.76 | 0.00 | 1.22 | 1.73 | 200-250 250-300 300-350 500-550 1000-1300 | (3.8,2.6) | noop +0.22 R+B +0.18 / R+A -0.62 L+A -0.06 |
| 448 | E | 10.1 | 3.28 | 0.03 | 1.77 | 1.08 | 250-300 300-350 | (3.7,2.2) | L+A+B +0.11 R+A +0.10 / R+B -0.27 noop -0.10 |
| 17 | M | 2.3 | 1.03 | 0.00 | 0.38 | 0.18 | 0-100 | (4.3,2.3) | up +0.22 L+B +0.22 / R+A+B -0.73 A -0.15 |
| 37 | M | 12.2 | 4.51 | 0.00 | 0.84 | 0.32 | 0-100 | (4.3,2.8) | L+A +0.14 noop +0.13 / R+A+B -0.61 R+B -0.19 |
| 213 | M | 15.3 | 4.68 | 0.05 | 1.12 | 0.62 | 100-200 | (4.8,3.1) | R+B +0.20 noop +0.05 / L+A -0.10 L+A+B -0.08 |
| 298 | M | 1.7 | 0.55 | 0.02 | 0.49 | 0.30 | 0-100 1300-4000 | (4.1,2.8) | R+A +0.31 L+A+B +0.24 / R+B -0.22 R+A+B -0.18 |
| 307 | M | 15.7 | 2.78 | 0.17 | 1.06 | 0.43 | 0-100 400-450 900-1000 | (3.8,5.1) | R+B +0.18 down +0.06 / R+A -0.13 L+A+B -0.11 |
| 329 | M | 6.7 | 0.81 | 0.38 | 1.70 | 0.89 | 550-600 600-640 | (2.2,2.9) | L+A+B +0.14 L+A +0.12 / R+A+B -0.30 R+B -0.11 |
| 370 | M | 7.3 | 1.76 | 0.01 | 0.52 | 0.57 | 0-100 720-760 760-800 900-1000 | (3.5,3.6) | L+A +0.14 L+A+B +0.09 / R+B -0.13 R+A -0.12 |
| 382 | M | 7.0 | 0.65 | 0.26 | 0.65 | 0.43 | 0-100 400-450 500-550 550-600 800-850 | (3.7,2.7) | L+A+B +0.38 L+A +0.30 / R+A+B -0.73 R+B -0.42 |
| 397 | M | 2.7 | 0.75 | 0.02 | 0.40 | 0.24 | 0-100 500-550 | (4.1,2.7) | L+A +0.12 down +0.08 / R+A+B -0.35 R+B -0.06 |
| 421 | M | 2.1 | 0.40 | 0.01 | 0.79 | 0.72 | 0-100 1000-1300 1300-4000 | (3.8,2.6) | L+A +0.18 L+A+B +0.15 / R+A+B -0.27 R+A -0.23 |
| 486 | M | 52.2 | 2.58 | 0.21 | 0.87 | 0.55 | 500-550 900-1000 | (2.7,3.4) | R+A +0.11 R+B +0.11 / L+A+B -0.13 L+A -0.05 |
| 510 | M | 2.4 | 0.72 | 0.00 | 0.56 | 0.25 | 0-100 400-450 | (2.9,3.0) | R+A +0.17 L+A +0.16 / R+B -0.35 R+A+B -0.34 |
