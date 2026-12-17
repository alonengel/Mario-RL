# jump-phase: can we tell ascending / descending / ground from pictures and from hidden units?

Data: baseline call 000 only (13143 trace rows, 13053 rebuilt rows). No game play, no scoring calls, no fitting.
All code is in this folder; run from `<packet>` in the order
`scroll.py -> pano.py -> locate.py -> labels.py -> units_phase.py / units_motion.py / units_paired.py / units_table.py
-> a_adv_phase.py -> detectors.py -> edit_effect.py / edit_detail.py -> conv_phase.py`.

## Answer in brief

1. **From the pictures: yes.** Mario can be located in every recorded picture. His column comes from `x_before` and a
   registered absolute scroll, which is exact to about 1 column. His feet row comes from background subtraction plus
   a tracker. From that, GROUND / UP / DOWN labels pass hard physics checks: 97.4% of on-ground A presses are followed
   by a rising picture. Only 15 of 5963 ground pictures with A already held (0.25%) are followed by a take-off, which
   should be impossible.
2. **From the hidden units: no usable DOWN detector.** No unit, and no simple sum of a few, separates DOWN rows from
   UP and GROUND rows.
   - The best unit is u89, HIGH regime only (it is silent when Qmax <= 20). It fires in 66% of DOWN rows, 55% of UP
     rows and 47% of GROUND rows. Rank AUC is 0.57 for DOWN>UP and 0.64 for DOWN>GROUND.
   - In the LOW regime every unit is flat across phases; the best AUC is 0.55.
   - Single conv features (the input of Linear 7) are no better in the HIGH regime: best AUC(DOWN vs UP) is 0.64,
     or 0.69 in the inverse direction.
3. **The A-held landing problem is large.**
   - 75% of the 617 landings happen with A held (50% outside the 5 time-out episodes; 41% in the HIGH regime).
   - After such a landing, the first ground decision again holds A in 81% of cases, so no jump can start. The next
     take-off comes after a median 8 ground decisions, versus 2 when A was released (HIGH regime: 4 vs 2).
4. **The requested edit is not selective with the best candidate.** With u89 and c = 0.22, the HIGH regime changes
   as follows:
   - 46% of A-choices in DOWN rows flip to the twin.
   - So do 31% in UP rows. Most of those are in the first three ascent decisions (32-36%), which would cut jumps short.
   - So do 31% in GROUND rows, mostly suppressing fresh presses.
   - A perfect detector at the same strength would flip 59% (HIGH) and 98% (LOW) of DOWN A-choices with no collateral.

## 1. Locator (`locate.py`, with `scroll.py`, `pano.py`)

**Horizontal scroll.**
- `scroll.py` registers consecutive pictures. It shifts the previous picture by s = 0..15 screen px with linear
  interpolation and compares rows 12-83; s < 16 avoids aliasing with the 16 px ground texture.
- The increment equals Mario's x change in 10401 of 13113 pairs. Most of the others are wall contacts: at pipes the
  screen scrolls on while Mario is pushed back (e.g. ep 3 pos 67: x 721->722, scroll 6).
- `pano.py` builds a median panorama of the static level in level coordinates and registers every picture to it.
  For all 13143 pictures this agrees exactly with the cumulative pairwise scroll, up to one constant per episode:
  0 for 26 episodes, and 13 / 7 / 10 / 31 px for eps 0 / 8 / 10 / 27, whose random start had already scrolled.
- Residual of the registration: median 0.25, max 2.0 grey levels.
- Mario's screen x is m = x_before - S. During steady scrolling it is 115 px (picture columns 37.7-43). After a wall
  contact it can settle higher, e.g. 122 and then 131 px in ep 2. It is exactly 0 when Mario is pushed against the
  left screen edge (8992 pictures, almost all in the time-out episodes).

**Vertical position.** The column band (screen x m-3..m+19) is known. Inside it:
- Evidence = |picture - panorama| above a noise floor. The noise floor is the per-pixel IQR of the panorama samples,
  which is large at flashing '?' blocks and at Goomba paths.
- Colour compatibility: 99.6% of Mario's pixels over sky lie in 95..175. 20% of other moving objects fall outside
  that range (Goomba black, white score text), and such pixels count -2x.
- Motion weight: pixels unchanged versus the scroll-compensated picture 1-2 decisions earlier get weight 0.3. This
  handles squashed Goombas and used blocks.
- A 6-row window gives a feet-row score. A per-episode Viterbi path tracks it, allowing |dy| <= 10 rows per decision
  and a re-acquisition jump at a cost of 300.
- Output `loc.npz`: feet row `y`, `top`, band columns, `m`, `S`.

**Development.**
- v1 failed on 5 of 24 stratified frames. When Mario jumps over a Goomba, the Goomba has 2-4x his evidence
  (ep 20 pos 81-93: W 560-1010 vs about 260). Score popups also grabbed the box (`diag2.png`, `val_strat1.png`).
- v2 added the colour term but still followed a squashed Goomba on the bright bush before pipe 3, a recurring stomp
  spot (`band_e13.png`).
- v3 (final) changed 29 frames by more than 3 rows; all 20 sampled were correct (`val_v3_changed.png`).

**Validation of the final version** (all PNGs viewed; red box = band x [top-1, feet+1]):

| set | frames | Mario inside box, extent right | partial / unclear |
|---|---|---|---|
| `final_val_random.png` (uniform random rows) | 25 | 24 | 1 (box only 2 rows tall, Mario at screen edge on pipe 2) |
| `val3_strat_a.png` + `final_val_strat.png` (non-time-out episodes, stratified by feet row 17..86) | 48 | 45 | 3 (2 against hill/bush, feet 2-3 rows high; 1 unclear on the starting hill, ep 21 pos 16) |
| `final_val_lowconf.png` (25 lowest-confidence frames) | 25 | 21 (static Mario on pipe 2) + 3 (Mario below picture in a pit, reported as feet 82-83) | 1 (ep 17 pos 82) |
| `val_v3_changed.png` (v2 vs v3 disagreements) | 20 | 20 | 0 |
| sequences `band_e8/e17/e17b/e22/e24/e2b.png` | 84 | 84 (box on Mario) | feet 1-3 rows high on hills: ep 8 pos 22, ep 2 pos 321-324 |

- **Uncertainty.** On the 73 uniform and stratified frames: about 95% fully right, the rest partial, and 0 frames
  where the box missed Mario. The known weakness is feet rows read 1-3 rows too high in front of the green hills,
  where Mario's shoes share the hill's grey level.
- **Real trajectories confirmed.**
  - ep 22 pos 42-55: landing on the block row, then a running jump with A held 8 decisions, up to feet row 20.
  - ep 24 pos 188-199: rising beside pipe 3, then standing on its top at feet 49-50.

## 2. Labels (`labels.py`, `labels.npz`: `phase` 0 GROUND 1 UP 2 DOWN 3 APEX 4 UNSURE, `land`)

**Support levels.**
- Ground is level 72 everywhere.
- Elevated levels come from runs of 4 or more pictures with feet within ±1 of the run median. The run's last picture
  is dropped, and the x range is dilated by ±2 px. They match the 1-1 geometry:
  - block row 49/50, x 289-379
  - pipe 1 top 60, x 450-478
  - pipe 2 top 55/56, x 597-647
  - pipe 3 top 49/50, x 721-770
  - pipe 4 top 50, x 897-921
- A jump apex is flat for at most ~3 decisions, so it does not create a level.

**Rules for picture k**, using the feet f and centre c of pictures k-2..k only:
- GROUND if the feet are at a support level L, under one of three cases:
  - (a) L-1 <= f <= L+1 and not rising.
  - (b) L-3 <= f <= L+1, with feet and top static (the hill tolerance).
  - (c) a hill landing: feet 2-3 rows high, top at standing height, moving down.
- Otherwise UP / DOWN from the change in centre row (|dc| >= 0.75, or a 2-step change >= 1).
- APEX if neither applies; it is folded into GROUND when at a support level. 90 of 102 APEX rows were a 1-row
  detection glitch on pipe 2.
- Feet >= 82 counts as DOWN (falling into a pit).
- LAND = a DOWN row whose next picture is GROUND; the landing happens during that decision.

**Counts (13053 rebuilt rows).**
- All rows: GROUND 7865, UP 3499, DOWN 1673, APEX 9, UNSURE 7.
- Without the 5 time-out episodes (3131 rows): 1463 / 1068 / 587.
- LAND: 617 rows (HIGH regime 172, LOW 445).

**Physics checks** (`labels_out.txt`):
- On-ground presses: 615 GROUND rows with an A press at that decision (A in a_k, not in a_k-1); 599 (97.4%) are UP
  at the next picture and 7 stay GROUND.
- Take-offs: 638 GROUND->UP transitions, 599 (93.9%) with such a press. The 39 without a press are
  (`nopress_count.py`):
  - 14 at x < 100, in front of the big starting hill (feet jitter);
  - about 20 at the two Goomba spots, x 678-725 and x 800-895. These are stomp bounces; verified for ep 17 pos 228
    in `band_e17b.png` (score popup, second Goomba squashed) and for eps 3 and 5 at pos 64 and 81;
  - about 5 others (e.g. ep 11 pos 25, which is jitter).
- GROUND rows where A was already held: 5963, of which only 15 (0.25%) are followed by UP. That is physically
  impossible except for stomp bounces, so it is an upper bound on false take-offs.
- Ascent with A held on every decision: 214 runs of 7 UP pictures and 26 of 8. This matches -4 px/frame with A-gravity
  0.125 px/frame², about 8 decisions. Ascents where A was released: 3-6 pictures.
- Descent: DOWN runs of 2 pictures (228), 3 (281), 4 (43). The fall speed is 6-7 rows (17-20 screen px) per decision,
  so apex to touchdown takes 3-4 decisions including the landing decision.
- Timing caveat: the picture appears to lag the game state by about one frame. In ep 2 pos 132-134, a press made when
  the picture still shows Mario 2 rows above the ground starts a jump. So a landing can occur one decision earlier
  than LAND suggests.

## 3. Hidden units by phase (`units_phase.txt`, `units_motion.txt`, `units_paired.txt`, `units_table.txt`)

Pooled over all rows, most apparent phase effects are regime effects: DOWN is relatively more frequent in the HIGH
regime. So everything below is split by regime (HIGH = Qmax > 20).

**HIGH regime** (GROUND 759, UP 977, DOWN 541, LAND 172 rows).
- No unit fires mainly on DOWN.
- Best DOWN-side unit: u89, firing G 47% / U 55% / D 66% / LAND 62%, mean activation 3.2 / 5.0 / 6.5 / 5.4.
- UP-side units:
  - u448: firing G 41% / U 60% / D 37%; AUC(D>U) 0.35; r(activation, vertical velocity | air) = -0.25, which is the
    strongest velocity coding of any unit.
  - u228: 32 / 41 / 30%.
- GROUND-side units: u17 23 / 3 / 4%, u370 48 / 24 / 16%, u432 52 / 23 / 20%, u244 52 / 24 / 23%, u397 24 / 4 / 6%.
- Air versus ground: best AUC 0.67 (u429, u148, u162).
- Height in the air: |r| <= 0.38 (u273, u343, u248).

**LOW regime** (GROUND 7106, UP 2522, DOWN 1132, LAND 445 rows).
- The always-on "stuck" units are flat across phases, e.g. u349 at 13.8 / 13.3 / 13.2 / 13.4 and u432 at
  10.8 / 10.7 / 10.5 / 10.6.
- Best DOWN-vs-UP AUC 0.55 (u137); best air-vs-ground AUC 0.72 (u129).

**Within-jump paired test** (controls for place). 540 jumps (UP run >= 2 then DOWN run >= 2), 125 of them HIGH.
Comparing the last 2 UP pictures with the first 2 DOWN pictures (same jump, similar height, opposite velocity):
- HIGH: running units 248, 92, 310, 305, 343 and 166 are lower on descent in 76-82% of jumps (median drop about 3 on
  about 20).
- Only 181 (68% of 92 jumps), 153 (68% of 80) and 70 (64% of 67) rise on descent.
- At the LAND row, the "stuck" units switch on: 349 in 97% of 31 jumps, 367 in 93% of 14, 322 in 85% of 41, 432 in 84%
  of 50, 137 in 80% of 44. This looks like a value drop at touchdown, not a phase code: these units fire on GROUND rows
  even more (66%).
- LOW: paired differences are about ±0.1 for the frequently active units. The few units with ±0.4-0.6 (329, 382,
  213) are active in only about 27 of 415 jumps.

**Candidate detectors** (`detectors.txt`, HIGH regime). Each line gives the fraction of rows above the threshold, for
DOWN / LAND / UP / GROUND:
```
u89 > 0                       0.66 / 0.62 / 0.55 / 0.47
u89 > 4.54 (DOWN median)      0.50 / 0.44 / 0.41 / 0.29
u89 > 12.1 (DOWN p75)         0.25 / 0.20 / 0.16 / 0.07
u181+u153+u70 > 16.1          0.50 / 0.45 / 0.42 / 0.51
u89+u181+u153+u70 > 20.9      0.50 / 0.34 / 0.40 / 0.40
349+367+322+432+137 > 0       0.37 / 0.52 / 0.42 / 0.66      (LOW regime: 1.00 in every phase)
```
**Conv features** (`conv_phase.txt`).
- HIGH: no single feature has AUC(DOWN>UP) >= 0.75 (range 0.31-0.64); best DOWN>GROUND is 0.73 (0.21 inverse).
- LOW: features at grid column 0 reach 0.78 (DOWN>UP) and 0.91 (DOWN>GROUND). Mario is fixed at the left screen edge
  there, so these features encode position, not a general code.

**Full table** (`units_table.txt`) of the 67 alive units, firing % and mean activation per phase:
```
unit | HIGH fire% G U D LAND | mean G U D LAND        || LOW fire% G U D LAND | mean G U D LAND
  15 |  64  63  59  58 |   5.2   9.4   6.3   5.8 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
  17 |  23   3   4   8 |   2.0   0.2   0.3   0.5 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
  20 |  61  80  77  74 |   8.2  11.7  10.3  10.1 ||   0   1   1   0 |   0.0   0.0   0.0   0.0
  26 |   4   4   4   3 |   0.2   0.3   0.2   0.3 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
  37 |  70  61  66  60 |   5.7   4.3   4.3   4.3 ||   0   0   0   1 |   0.0   0.0   0.0   0.0
  70 |  46  52  47  48 |   2.3   5.1   4.2   3.3 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
  79 |  97  96  98  98 |  20.2  23.6  23.0  21.7 ||   0   1   1   1 |   0.0   0.0   0.0   0.0
  89 |  47  55  66  62 |   3.2   5.0   6.5   5.4 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
  92 |  93  94  95  92 |  19.4  22.2  20.2  19.7 ||   0   1   1   0 |   0.0   0.0   0.0   0.0
  93 |  28  55  48  45 |   2.5   5.0   4.1   3.4 ||  23  13  13  12 |   0.6   0.3   0.3   0.3
 102 |  99  96  99  98 |  27.5  26.3  27.2  26.9 ||   0   1   1   1 |   0.0   0.0   0.2   0.0
 122 |   7  10   8   5 |   0.7   0.7   0.6   0.5 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 129 |  32  55  53  51 |   2.1   3.5   3.9   4.2 ||  97  99  98  97 |   2.5   3.1   2.9   2.8
 132 |  94  91  96  93 |  18.3  19.4  18.8  17.0 ||   0   1   1   0 |   0.0   0.0   0.0   0.0
 137 |  20  23  14  19 |   1.2   1.0   0.8   0.9 || 100 100 100 100 |  10.5  10.5  10.8  10.8
 139 |   4   6   5   6 |   0.2   0.2   0.3   0.3 ||   0   0   1   0 |   0.0   0.0   0.0   0.0
 148 | 100 100 100 100 |  34.0  37.4  35.3  34.7 || 100 100 100 100 |  52.7  52.6  52.3  52.5
 153 |  50  42  44  38 |   3.0   4.5   3.5   3.0 ||   1   0   0   0 |   0.1   0.0   0.0   0.1
 159 |   0   2   5   2 |   0.0   0.1   0.3   0.3 ||   0   0   0   0 |   0.0   0.0   0.0   0.1
 162 |  91  95  97  97 |   9.5  13.6  12.3  12.1 ||   0   0   1   1 |   0.0   0.0   0.0   0.0
 166 |  92  96  96  92 |  16.8  19.2  17.5  17.2 ||   0   1   1   2 |   0.0   0.0   0.1   0.0
 170 |  97  96  99  98 |  20.5  22.1  21.5  20.7 ||   0   1   1   1 |   0.0   0.0   0.0   0.0
 179 |  97  97  98  98 |  20.9  23.3  21.9  21.7 ||   0   1   1   1 |   0.0   0.0   0.1   0.0
 181 |  74  53  65  60 |  11.7   5.7   7.8   7.6 ||   1   0   1   0 |   0.0   0.0   0.2   0.0
 189 |  48  49  52  47 |   3.5   4.2   3.8   3.7 ||   2   1   1   2 |   0.1   0.0   0.1   0.1
 213 |  75  67  66  67 |   5.0   5.3   4.3   4.2 ||   2   6   7   5 |   0.0   0.1   0.1   0.1
 227 |  72  75  72  72 |   5.4   7.0   6.2   5.3 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 228 |  32  41  30  31 |   2.4   5.5   2.8   3.3 ||   0   0   0   0 |   0.0   0.0   0.1   0.0
 230 |  86  83  84  85 |  13.4  12.5  13.1  13.0 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 234 |  95  94  96  92 |  21.2  22.9  21.7  20.5 ||   1   1   1   1 |   0.0   0.0   0.0   0.0
 244 |  52  24  23  27 |   3.2   1.5   1.2   1.5 ||  94  92  94  95 |   5.4   5.8   5.7   5.8
 248 |  92  96  97  95 |  18.4  21.2  19.1  18.4 ||   0   1   1   1 |   0.0   0.0   0.0   0.0
 258 |  72  72  75  71 |   3.4   6.6   5.9   5.2 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 267 |  99  98  99  98 |  32.5  30.6  34.0  32.5 ||   4   7   9   9 |   0.3   0.5   0.8   0.7
 273 |  49  61  55  55 |   2.9   6.7   4.5   4.4 ||   3   7   8   7 |   0.1   0.2   0.3   0.2
 280 |  99  99 100 100 |  24.4  25.4  25.6  25.3 ||   0   1   2   2 |   0.0   0.0   0.1   0.0
 298 |  14   3   4   6 |   1.0   0.1   0.3   0.3 ||   0   0   1   0 |   0.0   0.0   0.2   0.0
 305 |  87  91  94  91 |  12.1  14.1  13.5  12.0 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 307 |  42  44  35  32 |   2.8   2.8   2.6   2.4 ||   6  16  15  14 |   0.1   0.3   0.3   0.4
 310 |  91  92  93  90 |  17.4  20.5  18.1  17.5 ||   0   1   0   0 |   0.0   0.0   0.0   0.0
 313 |  99  97  98  98 |  24.4  25.4  23.2  23.5 ||   4   8   9   9 |   0.2   0.6   0.7   0.6
 322 |  16  19  17  25 |   1.5   1.3   1.1   1.7 || 100 100 100 100 |  14.9  14.5  14.5  14.6
 329 |   8  21  13  16 |   0.3   1.1   0.6   1.0 ||   4   7   7   7 |   0.3   0.6   0.7   0.6
 335 |  46  26  30  37 |   2.8   1.6   1.5   1.9 ||  97  95  96  97 |   3.3   2.7   2.8   3.0
 339 |  75  74  69  70 |   9.5  11.5   9.4   9.8 ||   0   0   0   0 |   0.0   0.0   0.1   0.0
 343 |  82  84  79  76 |  10.1  13.2  10.5  11.0 ||   8  10   9   9 |   0.0   0.1   0.1   0.1
 349 |  13  14  10  15 |   0.9   0.8   0.6   0.8 || 100 100 100 100 |  13.8  13.3  13.2  13.4
 367 |   5  10   6   6 |   0.1   0.4   0.2   0.3 || 100 100  99  99 |   7.9   8.0   7.8   7.9
 370 |  48  24  16  17 |   3.0   1.2   0.9   0.9 ||   1   4   3   3 |   0.0   0.0   0.0   0.0
 379 |  12  11  10  10 |   0.5   0.6   0.5   0.5 ||  99 100 100  99 |   9.6   9.5   9.4   9.3
 382 |  23  10  10  19 |   0.8   0.3   0.4   0.8 ||   4   7   7   7 |   0.2   0.5   0.5   0.4
 389 |  96  96  96  94 |  19.0  20.8  19.8  19.4 ||   0   1   1   2 |   0.0   0.0   0.1   0.0
 397 |  24   4   6   8 |   1.3   0.2   0.3   0.4 ||   0   0   1   0 |   0.0   0.0   0.2   0.0
 399 |  18  23  26  20 |   0.8   0.9   0.9   0.8 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 411 |  65  65  57  62 |   6.6   7.1   5.4   6.0 ||   5   7   7   6 |   0.1   0.1   0.3   0.1
 421 |  14   7   8   8 |   0.5   0.3   0.4   0.4 ||   0   0   1   0 |   0.0   0.0   0.1   0.0
 427 |  92  94  97  95 |  11.8  16.6  13.8  13.5 ||   0   2   2   3 |   0.0   0.0   0.1   0.0
 429 |  59  77  84  74 |   9.8  19.4  16.6  13.9 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 432 |  52  23  20  34 |   2.1   0.8   1.0   1.9 || 100 100 100 100 |  10.8  10.7  10.5  10.6
 446 | 100 100 100 100 |  61.3  62.2  63.0  61.8 || 100 100 100 100 |  51.6  50.7  50.7  50.8
 447 |  94  88  94  94 |  14.9  20.1  18.5  17.2 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
 448 |  41  60  37  36 |   2.3   5.2   2.1   1.7 ||   1   1   1   2 |   0.0   0.0   0.0   0.0
 463 |  31  19  15  21 |   1.2   1.1   0.6   1.2 || 100 100 100 100 |   9.6   8.2   8.2   8.2
 471 |  99  99 100  99 |  24.2  25.6  24.8  24.6 ||   4   8   9   9 |   0.4   1.0   1.2   1.0
 480 |  97  96  98  98 |  21.8  23.9  23.3  22.5 ||   1   1   1   1 |   0.0   0.0   0.1   0.0
 486 |  63  54  55  55 |   3.2   2.4   2.5   2.5 ||  45  62  60  61 |   0.2   0.3   0.3   0.3
 510 |  16   8   6   9 |   1.0   0.4   0.3   0.5 ||   0   0   0   0 |   0.0   0.0   0.0   0.0
```

## 4. A-advantage, landings with A held, blocked jumps (`a_adv_phase.txt`)

A-advantage of the chosen A-action over its twin, policy decisions only:
```
             phase      n     p10   p25   median  p75   p90   frac<0.5
HIGH (>20)   GROUND    303   0.55  1.01   2.32   5.58  11.09   0.09
             UP        636   0.70  1.82   5.02  11.32  16.99   0.08
             DOWN      264   0.40  0.88   2.00   4.03   6.90   0.13
             LAND       66   0.31  0.69   1.59   2.91   6.03   0.15
LOW (<=20)   GROUND   6129   0.24  0.32   0.36   0.41   0.48   0.90
             UP       2117   0.26  0.32   0.37   0.44   0.51   0.89
             DOWN      965   0.23  0.30   0.36   0.42   0.49   0.91
             LAND      388   0.22  0.25   0.34   0.39   0.48   0.92
```
**How often A is held** (policy decisions):
- HIGH: GROUND 42%, UP 68%, DOWN 51%, LAND 41%.
- LOW: 91 / 88 / 89 / 91%.

**Actions chosen in DOWN rows:**
- HIGH: R+A+B 170, R+B 119, noop 96, R+A 46, L+A 39, up 22.
- LOW: L+A+B 614, A 274, up 94, R+A+B 38.

So the A-preference is weaker when descending and landing than when rising, but only in the HIGH regime. In the LOW
regime it is the same small 0.36 in every phase.

**Landings** (DOWN at k, GROUND at k+1). "Held" = a_k holds A. "Blocked" = a_k+1 also holds A (the net wants A on the
ground but no press is possible). "Ground decisions to take-off" = decisions on the ground before the next UP picture,
median and mean.

| subset | landings | A held | blocked of held | ground decisions to take-off, held | same, released | took off again, held / released |
|---|---|---|---|---|---|---|
| all episodes | 617 | 464 (75%) | 374 (81%) | 8 / 15.7 | 2 / 2.6 | 432/464 / 144/153 |
| excl. 5 time-outs | 197 | 98 (50%) | 74 (76%) | 6 / 10.0 | 2 / 2.8 | 70/98 / 92/99 |
| HIGH (Qmax > 20) | 172 | 70 (41%) | 46 (66%) | 4 / 7.5 | 2 / 3.0 | 48/70 / 93/102 |
| LOW (Qmax <= 20) | 445 | 394 (89%) | 328 (83%) | 8 / 16.7 | 1 / 1.8 | 384/394 / 51/51 |

- In total there were 5821 blocked A-decisions on post-landing ground stretches after A-held landings, versus 2 after
  A-released landings.
- **Example, `trap_e0.png`** (ep 0, first Goomba): random L+A at pos 15 starts a jump, then R+B releases A, which cuts
  the jump short. R+A+B at pos 19, while descending, is a wasted press. A is then held from pos 19 through the landing
  (picture 22) and on the ground at pos 22-25 (L+A, L+A, R+A+B, R+A+B). It is first released at pos 26 (R+B), too
  late: the Goomba arrives and Mario dies at x 305.
- **Example, ep 2 pos 340** (x 1220, Qmax 96): R+A+B four times, then L+A twice, on the ground.

## 5. Offline effect of the requested edit (`edit_effect.txt`, `edit_detail.txt`)

The edit: for detector units u, W9[twin,u] += c and W9[A-variant,u] -= c, for the pairs (1,2), (3,4), (0,5), (6,7)
and (8,9). Only W9 changes, so the new Q is the recorded hidden times the new W9. The recomputed baseline argmax agrees
with the record in 99.85% of rows (float16 ties); changes are measured against the recomputed argmax.

**Choice of c.** The task asks for a twin change of about +1 in a typical DOWN row. The candidates are silent in the
LOW regime, so the typical DOWN activation is the median over HIGH-regime DOWN rows:
- u89: median 4.54, so c = 1/4.54 = 0.220.
- u89+u181+u153+u70: median 20.87, so c = 0.048.

The A-variant then loses the same amount, so the A-advantage drops by about 2 in a typical DOWN row. That is about the
HIGH-regime DOWN median of 2.00.
```
A-choices flipped to the twin (policy decisions)   DOWN          LAND        UP            GROUND
u89, c=0.220   HIGH                                122/264 46%   22/66 33%   197/637 31%   93/303 31%
               LOW                                 0             0           0             0
u89+181+153+70, c=0.048  HIGH                      158/264 60%   40/66 61%   202/637 32%   152/303 50%
               LOW                                 7/965 1%      2/388       2/2117        43/6131 1%
ORACLE (+-1 on exactly the DOWN rows)  HIGH        157/264 59%   43/66 65%   0             0
               LOW                                 950/965 98%   383/388 99% 0             0
```
- **The sum is non-selective.** With the 4-unit sum, the median twin gain is 1.00 in DOWN rows but also 0.89 in UP and
  0.87 in GROUND rows.
- **No action ever flips towards A.** Most common changes for u89: R+A+B->R+B (119), L+A->noop (46), R+A+B->noop (44).
- **Where the u89 UP flips fall** (share of A-choices flipped, by position in the ascent):

  | ascent decision | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|
  | flipped | 36% | 32% | 27% | 20% | 16% | 35% | 68% | 67% |

  Releasing A at decisions 1-3 removes most of the jump height. At 7-8 it is harmless.
- **Where the u89 GROUND flips fall** (computed with c rounded to 1/4.54, so 94 flips instead of 93):
  - Previous decision held A: 39 of 163 flip (24%). Here the flip is a release, which enables the next jump.
  - Previous decision without A: 55 of 140 flip (39%). Here the flip suppresses a fresh press, so the jump is delayed.
- **Conclusion.** No usable DOWN detector exists among the hidden units. The best candidate hits early ascent and
  fresh on-ground presses about as often as descent.

## Caveats

- **Label errors.** Labels inherit locator errors: feet 1-3 rows high on hills, and the starting-hill jitter (14
  spurious take-offs at x < 100). Stomps on Goombas count as landings and their bounces as
  UP. The one-frame picture lag (section 2) can shift a landing by one decision.
- **Regime imbalance.** The 5 time-out episodes give 9922 of the 13053 rebuilt rows. Their hops on pipe 2 at the left
  screen edge dominate the LOW-regime statistics.
- **Only 125 HIGH-regime jumps.**
- **Offline only.** Argmax changes are measured on recorded states. Real games diverge after the first changed
  decision, so these are not score predictions.
- **Statistics only.** No model was fitted. The AUCs and correlations are descriptive, and the candidate detectors were
  picked by hand from these tables.

## Files (this folder)

- **Code:** `scroll.py`, `pano.py`, `locate.py`, `labels.py`, `units_*.py`, `a_adv_phase.py`, `detectors.py`,
  `edit_effect.py`, `edit_detail.py`, `conv_phase.py`.
- **Helpers:** `viz.py`, `vizband.py`, `vizseq.py`, `labseq.py`, `locdebug.py`, `bgdiag.py`, `pixdump.py`,
  `jitter.py`, `restruns.py`, `apexlist.py`, `cmp_versions.py`, `colstats.py`, `locstats.py`, `nopress_count.py`,
  `explore.py`, `scroll_check.py`, `abs_scroll.py`, `drift_check.py`.
- **Data:**
  - `scroll.npz` (pairwise increments)
  - `pano.npz` (panorama, absolute scroll `S`, screen x `m`)
  - `loc.npz` (feet `y`, `top`, band columns)
  - `labels.npz` (`phase` per trace row, `valid` = rebuilt, `land`)
  - `loc_v2.npz` (previous locator version)
  - `pano_med.npy`, `pano_iqr.npy`
- **Text outputs:** `labels_out.txt`, `units_phase.txt`, `units_motion.txt`, `units_paired.txt`, `units_table.txt`,
  `a_adv_phase.txt`, `detectors.txt`, `edit_effect.txt`, `edit_detail.txt`, `conv_phase.txt`.
- **Final-version PNGs:** `final_val_random.png`, `final_val_strat.png`, `val3_strat_a.png`, `final_val_lowconf.png`,
  `val_v3_changed.png`, `band_e8.png`, `band_e17.png`, `band_e17b.png`, `band_e22.png`, `band_e24.png`,
  `band_e2b.png`, `trap_e0.png`.
- **Earlier-version or diagnostic PNGs:** `diag1.png`, `diag2.png`, `val_random1.png`, `val_strat1.png`,
  `val_strat1_v2.png`, `val_fixcheck.png`, `val_random2.png`, `val_lowconf.png`, `seq_e13.png`, `band_e13.png`.
