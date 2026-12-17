# LOW regime (Qmax <= 5): triggers, units, action preferences, and edits E1a/E1b/E1c

Analyst: low-regime. Data: call 000 only (baseline, 30 games, 13143 decisions). Everything here is offline. There was no game
play and no fitting. All numbers come from the scripts in this folder, run from `<packet>` (see section 7).

## 0. Summary

1. **Size.** 10526 of 13143 decisions (80%) have Qmax <= 5. Of these, 87% have Qmax < 0 (median -0.49, p99 4.1). 9532 of
   them (91%) come from the 5 time-limit games (3, 4, 15, 24, 28), and 9131 of those are spent standing at the **left
   screen edge**.
2. **Trigger.** 22 games enter the regime. In 20 the first low decision has Mario **directly left of a pipe whose top is
   above him**: pipe 3 (x 721-723) in 11 games, in the air sliding down its side after a jump that was too short; pipe 2
   (x 592-594) in 8, walked or landed into it; pipe 4 (x 891) in 1. The other 2 are the last decision before dying to the
   first Goomba (x 302-303).
3. **Units.** The regime is one shared hidden state, not one per situation. Units 322, 349, 432, 137, 379, 463, 367 are on in
   83-100% of low rows in every sub-situation (244, 335, 129: 57-100%).
   - They detect **"tall pipe in the middle of the screen with Mario not above its top"**: while running they rise as the
     next pipe comes within about 40 px, and they go off when Mario rises above the pipe top, even with no scrolling.
   - They **stay on at the left edge**, 110 px from the pipe, because the camera never scrolls back and the pipe is still at
     screen centre.
   - Neither "static input" nor "Mario near the left edge" explains them (section 2).
4. **Why R+A+B loses (mean gap 2.2).** Against R+A+B: u349 (+16.8 mean term), u322 (+7.2), u367 (+6.6), u432 (+5.3),
   u379 (+2.7). For R+A+B: u148 (-15.0), u446 (-7.9), u137 (-6.6), u463 (-4.4), u244 (-2.0) and the bias (-0.48). Every
   other action is within about 1 of the max, so on near-static frames the argmax flickers among A, L+A+B, up and R+A.
5. **Behaviour.** The low policy holds A in 91-98% of its decisions: at the pipe base R+A 59%, L+A+B 26% (the A-held trap);
   arriving at the pipe L+A+B 74% (starts the retreat); at the left edge L+A+B 50%, A 39%, up 9% (the permanent loop).
6. **Edits** (argmax on the 13053 rebuilt rows):
   - E1a changes 83% of low rows, mostly to R+A+B (median winning margin 1.0); E1b 98.5%, to R+B; E1c 98.5%, to R+A+B
     (median margin 18).
   - In Qmax > 50 rows: E1a changes 4.3%, E1b 7.9%, E1c 2.1%.
   - Each edit makes the whole low regime pick ONE action (E1a/E1c: A always held; E1b: A always released). None can produce
     the release->press sequence a jump needs.
   - Each also removes the policy-chosen half of the recorded pipe-base escapes: E1a 6 of 7 policy releases, E1c all 7, E1b
     all 12 policy presses. Random actions must then supply the missing half: 2.9% per decision (E1a/E1c), 2.1% (E1b).
7. **What the low regime should prefer:** **R+B** (run right, A released) while Mario is away from the pipe or still moving
   (edge, retreat, arriving or falling beside the pipe); **R+A+B only once he stands settled at the pipe base**, where A has
   been released and the press starts a full jump. Rising states already hold R+A+B by a margin of 5-17. If only one
   low-regime action is possible: R+A+B at the pipe base, R+B at the edge.

## 1. Sub-situations of the low regime (task 1)

**Definitions.** Every row gets one label, with precedence death > pipe > retreat > other (`lr_common.situations`,
`s4_units.py`):
- **pipe** (i): |x - {594, 722, 898}| <= 6 and |dx| <= 2 (dx = x change caused by the previous decision). This includes
  Mario sliding down the pipe side, where x stays constant. x ~434 (pipe 1) never occurs in the low regime.
- **retreat** (ii): x <= (running max x so far) - 12.
  - Using the final episode max instead, as worded in the task, keeps 9416 of the 10160 rows. The other 744 are stalls in
    games that later escaped (ep 2: 159, 10: 162, 17: 150, ...).
  - Split into **edge** (Mario's screen x <= 8 px) and **retreat-move** (the rest). Screen x = x - screen-left, with
    screen-left taken from the pipe columns found in the picture (`s3_geometry.py`). The estimate is missing for only 9
    low rows (the first-Goomba and pit deaths).
- **death** (iii): the last 10 decisions of a game that ended "died".
- **other** (iv): the rest: low rows beside a pipe while x still changes (first collapse decisions, short moves).

Low-row counts (`s17_report_tables.py`; pipe rows by pipe: p2 27, p3 168, p4 27):

| ep | end | max_x | rows | low | pipe | edge | retreat-move | death | other |
|---|---|---|---|---|---|---|---|---|---|
| 1 | died | 722 | 69 | 3 | 0 | 0 | 0 | 3 | 0 |
| 2 | died | 1792 | 401 | 168 | 3 | 42 | 117 | 0 | 6 |
| 3 | timeout | 722 | 1993 | 1927 | 3 | 1818 | 103 | 0 | 3 |
| 4 | timeout | 722 | 1972 | 1906 | 3 | 1862 | 39 | 0 | 2 |
| 5 | died | 899 | 274 | 144 | 49 | 43 | 34 | 10 | 8 |
| 6 | died | 686 | 169 | 57 | 2 | 7 | 44 | 0 | 4 |
| 8 | died | 309 | 25 | 1 | 0 | 0 | 0 | 1 | 0 |
| 10 | died | 800 | 284 | 185 | 14 | 20 | 142 | 0 | 9 |
| 12 | died | 1231 | 248 | 67 | 6 | 0 | 53 | 0 | 8 |
| 13 | died | 723 | 67 | 5 | 0 | 0 | 0 | 5 | 0 |
| 15 | timeout | 722 | 1990 | 1919 | 2 | 1878 | 38 | 0 | 1 |
| 17 | died | 1410 | 360 | 175 | 13 | 50 | 100 | 3 | 9 |
| 18 | died | 864 | 123 | 34 | 17 | 0 | 14 | 0 | 3 |
| 19 | died | 722 | 70 | 4 | 0 | 0 | 0 | 4 | 0 |
| 20 | died | 890 | 112 | 15 | 2 | 0 | 0 | 10 | 3 |
| 21 | died | 898 | 154 | 26 | 9 | 0 | 2 | 10 | 5 |
| 22 | died | 722 | 144 | 52 | 8 | 6 | 24 | 10 | 4 |
| 23 | died | 723 | 76 | 2 | 0 | 0 | 0 | 2 | 0 |
| 24 | timeout | 898 | 1989 | 1862 | 87 | 1690 | 78 | 0 | 7 |
| 26 | died | 1122 | 215 | 55 | 3 | 7 | 35 | 4 | 6 |
| 27 | died | 308 | 21 | 1 | 0 | 0 | 0 | 1 | 0 |
| 28 | timeout | 721 | 1993 | 1918 | 1 | 1883 | 31 | 0 | 3 |
| **all** | | | 13143 | **10526** | **222** | **9306** | **854** | **63** | **81** |

Games 0, 7, 9, 11, 14, 16, 25 and 29 never enter the regime.

**Behaviour per sub-situation.** Policy decisions only (`s8_stalls.py`, `s14_edit_details.py`). d3 is the mean |pic(i) -
pic(i-3)|; it is about 9 while running.

| sub | n | policy actions | holds A | P(A now / A before) | d3 median | argmax differs from previous row |
|---|---|---|---|---|---|---|
| pipe | 215 | R+A .59, L+A+B .26, A .11, R+A+B .03, R+B .02 | 98% | 0.97 | 0.41 | 24% |
| edge | 8857 | L+A+B .50, A .39, up .09, R+A .01, R+A+B .01 | 91% | 0.93 | 0.31 | 22% |
| retreat-move | 807 | A .25, L+A+B .24, R+A+B .10, R+A .10, L+A .08, L+B .07, up .07, R+B .06 | 77% | 0.88 | 0.36 | 40% |
| death | 62 | L+A+B .44, A .32, R+A .13, R+B .06, up .03 | 90% | 0.95 | - | - |
| other | 78 | L+A+B .74, R+A .12, A .10, R+B .03 | 96% | 0.92 | - | - |

What each sub-situation looks like:
- **(ii) edge** is the 5 permanent loops. In the pipe-3 games (3, 4, 15, 28) Mario stands **on top of pipe 2**, cut off by the
  screen edge, at x 611-612 (`img/crop_e3_100_112.png`). In game 24 (pipe 4) he stands on the ground at x 812
  (`img/crop_e24_270_294.png`, d3 0.02-0.14). He hops only when "up" (non-A) is followed by A.
- **(i) pipe base** is long A-held stalls, e.g. ep 24 pos 117-187 is 70 x R+A at x 722.
- **(iii) death** has three causes:
  - a Goomba walks into Mario while he is stuck holding A: ep 5 at x 818 (A x10), ep 21 at x 895 (A x9), ep 22 at x 720
    (R+A/L+A+B), ep 20 while retreating (L+A+B);
  - Mario dies 2-5 decisions after landing at the pipe-3 base (ep 1, 13, 19, 23);
  - pits with Qmax already -3 to -10 (ep 17 x 1410, ep 26 x 1121), and the first Goomba (ep 8, 27; 1 low row each).

## 2. What the low-regime units detect (task 2)

**Unit table** (`s4_units.py`). Columns: mean activation in low rows (all low / pipe / edge / retreat-move); mean in Qmax > 50
rows (fraction of those rows where the unit is active); W9 column centred over actions (only differences between actions
matter).

| unit | low all | pipe | edge | r-move | Qmax > 50 | R+B | R+A+B | A | L+A+B | role |
|---|---|---|---|---|---|---|---|---|---|---|
| 349 | 13.6 | 18.2 | 13.5 | 12.6 | 0.16 (.05) | -0.18 | **-1.05** | +.12 | +.24 | pipe-blocked, anti R+A+B |
| 322 | 14.8 | 16.6 | 14.9 | 13.0 | 0.29 (.07) | -0.25 | -0.38 | +.06 | +.16 | same, wider range (pipe <= 80 px) |
| 367 | 7.9 | 11.9 | 7.8 | 8.0 | 0.11 (.04) | -0.13 | **-0.73** | +.08 | +.12 | pipe touching (<= 16 px) |
| 432 | 10.8 | 12.0 | 10.9 | 9.2 | 0.98 (.30) | -0.09 | -0.38 | +.07 | +.17 | same; main unit against R+A |
| 379 | 9.6 | 8.8 | 9.9 | 7.7 | 0.17 (.06) | -0.06 | -0.23 | +.02 | +.08 | same |
| 137 | 10.6 | 13.3 | 10.5 | 9.8 | 0.65 (.14) | +0.15 | +0.52 | -.06 | -.14 | pipe ahead; on while rising; x~1410 pit |
| 463 | 9.0 | 17.0 | 8.4 | 12.5 | 0.60 (.15) | +0.09 | +0.41 | -.04 | -.11 | 2x higher at base than at edge |
| 244 | 5.5 | 7.4 | 5.4 | 5.6 | 1.62 (.29) | +0.16 | +0.28 | -.07 | -.11 | pipe <= 80 px |
| 335 | 3.0 | 8.7 | 2.5 | 5.8 | 1.72 (.30) | +0.00 | +0.16 | -.01 | -.04 | pipe-2 / pipe-4 base |
| 129 | 2.6 | 2.3 | 2.5 | 4.4 | 2.80 (.43) | -0.04 | -0.13 | +.02 | +.08 | weak, irregular |
| 148 | 52.8 | 54.1 | 53.6 | 45.2 | 35.1 (1.0) | +0.02 | +0.24 | -.03 | -.06 | always on, higher when low |
| 446 | 51.3 | 54.7 | 51.5 | 47.8 | 62.5 (1.0) | +0.08 | +0.12 | -.02 | -.05 | always on, lower when low |

**First low decision of each game** (`s5_first_drop.py`; `img/first_drop_A.png`, `img/first_drop_B.png`; the first-low frame
has a black bar). What is on screen is in summary item 2.
- Top-6 risers at that row (games counted): 349 (20), 367 (20), 432 (15), 137 (13), 335 (10), 148 (9), 329 (8), 463 (8),
  322 (7).
- Top-6 fallers (the running regime switching off): 267 (20), 153 (20), 471 (18), 102 (13), 280 (12), 170 (10), 189 (10),
  313 (5).

Means over 18 games at offsets -6 .. 0 from the first low row (+1 where given):

| | -6 | -5 | -4 | -3 | -2 | -1 | 0 | +1 |
|---|---|---|---|---|---|---|---|---|
| Qmax | 63 | 59 | 49 | 36 | 29 | 17 | 2.5 | |
| u349 | 1.1 | 1.8 | 2.5 | 5.4 | 9.5 | 14.3 | 18.0 | |
| u367 | 0 | 0 | 0 | 0.1 | 1.2 | 4.3 | 9.9 | |
| u463 | 1.1 | | | | | | 5.4 | 17.7 |
| u471 / u267 / u313 | 26 / 30 / 21 | | | | | | 2.3 / 6.5 / 0.3 | |

So the collapse combines two things: the running units fade out while the blocked-by-pipe units ramp up over about 3
decisions. In pipe-2 games, 335 and 329 rise instead of 137 and 432.

**Hypothesis tests** (`s6_unit_hyp.py`).

- **H2, "tall pipe right in front of Mario": supported for normal play.** For rows with Mario at the scroll position
  (screen x >= 80), activation grows as the distance to the next pipe's block point shrinks (S = scrolling, N = not):

  | dist (px) | 80-140 | 40-80 | 16-40 | 2-16 | 0-2 |
  |---|---|---|---|---|---|
  | u349 S | 0.05 | 0.98 | 8.3 | 13.6 | 15.2 |
  | u349 N | 0.17 | 0.75 | 15.4 | 17.5 | 14.5 |
  | u367 S | 0.18 | 0.00 | 1.9 | 7.1 | 9.5 |
  | u137 S | 0.03 | 0.41 | 5.4 | 11.0 | 12.4 |
  | u322 S | 0.15 | 3.95 | 10.6 | 11.6 | 13.5 |
  | low share S | 0 | 0 | .08 | .38 | .62 |

  **But the units key on the pipe's position on the screen, not on Mario:**
  - In every stall screen the blocking pipe sits at picture column 33-41 (screen centre), because the camera stopped when
    Mario reached the base.
  - At the static left edge the units stay almost as high as at the base: on the pipe-3 screen u349 is 13.9 at the edge vs
    17.5 at the base, u367 8.2 vs 12.0 (`s16_contrasts.py`).
  - They go off when Mario rises above the pipe top, **without any scrolling**:
    - ep 6 pos 153-159: u349 16.5 -> 3.8 -> 3.2 -> 0.5 -> 0, u367 12.6 -> 0, while Qmax rises 7 -> 62;
    - ep 5 pos 136-143: u349 11.8 -> 0, Qmax 16 -> 96 (`img/crop_e5_128_146.png`; ep 18, 24 and 17 look the same in
      `s7_clearances.txt`).
  - While Mario flies over pipe 2 (pipe at screen centre, Mario above it), u349 and u367 are exactly 0 (ep 1, 3, 4, 5, 9).

  Montages `img/units_A.png` (349, 367, 322, 432) and `img/units_B.png` (137, 463, 379, 244), one row per unit, show: top
  frames overall = Mario low beside pipe 3 or 4; typical low frames = a static screen with the pipe at centre and Mario at
  the far left; top frames with Qmax > 50 = Mario mid-air left of pipe 4, below its top. u137's strongest activation is at
  the x 1410 pit death (33.9); it also fires at x 1187-1220.

- **H1, "screen not scrolling / 4 pictures nearly identical": not the main driver.**
  - At equal pipe distance, scrolling and non-scrolling rows give similar activations (table above). Only at 16-40 px are
    non-scrolling rows higher, and there Mario is also on the ground.
  - Inside the low regime the units are slightly *higher* when frames change. Spearman correlation with d3: u367 +0.70,
    u137 +0.64, u244 +0.41, u432 +0.34, u349 +0.31.
  - The negative correlation with scrolling over all rows (-0.4 to -0.55) is a confound: scrolling means running, which
    means no pipe at the centre.

- **H3, "Mario near the left screen edge": rejected.** In non-scrolling pipe-area frames, activation is flat across Mario's
  screen x:

  | Mario screen x (px) | 0-8 | 8-40 | 40-80 | 80-105 | 105-130 |
  |---|---|---|---|---|---|
  | u349 | 13.5 | 11.6 | 12.6 | 14.4 | 10.7 |
  | u367 | 7.8 | 7.2 | 8.3 | 9.7 | 5.6 |

  No unit is clearly higher at the edge; the largest difference is u129 at 2.5 vs 1.1. Edge and pipe base differ only in
  degree: on the pipe-3 screen (base vs edge) u463 15.9 vs 8.0, u367 12.0 vs 8.2, u446 58.1 vs 50.1, u335 5.5 vs 3.0; on the
  pipe-4 screen u463 21.3 vs 10.4, u335 9.4 vs 0.4.

The 7x7 spatial contribution maps (`s12_spatial.py`) are diffuse because the receptive fields are 36 px wide. The positive
drive comes from the ground-level band (grid row 5, columns 1-4); in running frames grid rows 3 and 6 at column 3 inhibit
the units.

## 3. Q decomposition in each sub-situation (task 3)

Method (`s9_decompose.py`, recorded hidden): a = the argmax of each row. The gap Q[a] - Q[b] = (b9[a] - b9[b]) + sum over
units u of h_u * (W9[a,u] - W9[b,u]). Values are means over the rows where a != b.

| sub (low rows) | vs R+A+B: gap | bias | 12 named units | other units | vs R+B: gap | vs R+A: gap |
|---|---|---|---|---|---|---|
| pipe (222) | 4.53 (p10 1.67) | -0.40 | +4.70 | +0.23 | 1.46 | 0.99 (R+A is argmax in 130) |
| edge (9306) | 2.06 (p10 1.03) | -0.48 | +2.63 | -0.08 | 0.82 | 0.38 |
| retreat-move (854) | 2.60 | -0.44 | +0.98 | +2.05 | 1.13 | 0.95 |
| death (63) | 5.13 | -0.45 | +2.29 | +3.29 | 1.77 | 1.55 |
| other (81) | 8.74 | -0.47 | +7.42 | +1.78 | 3.05 | 1.68 |

Largest unit terms (a positive term pushes the argmax over the compared action):
- **vs R+A+B, pipe:** u349 +21.8, u148 -14.0, u367 +10.0, u463 -8.1, u137 -7.9, u446 -7.7, u322 +7.4, u432 +4.4.
- **vs R+A+B, edge:** u349 +16.7, u148 -15.3, u446 -8.0, u322 +7.3, u137 -6.6, u367 +6.4, u432 +5.4, u463 -4.1.
- **vs R+B, edge:** u446 -5.6, u322 +5.3, u349 +4.8, u148 -3.1, u137 -2.7, u432 +2.2, u367 +1.8, bias -0.28. At the pipe
  base it is the same, with u349 +5.3 and u322 +5.2 on top.
- **vs R+A:** mainly u432 (+2.7 at the edge, +3.1 at the base), offset by u148 (-2.3).

**What makes R+A+B lose.** Over all 10372 low rows whose argmax is not R+A+B, the gap is 2.22 = bias -0.48 + units +2.70.
- Against R+A+B: **u349 +16.8, u322 +7.2, u367 +6.6, u432 +5.3, u379 +2.7**, u129 +0.5.
- For R+A+B: u148 -15.0, u446 -7.9, u137 -6.6, u463 -4.4, u244 -2.0, u335 -0.5.

Mean Q[a] - Qmax at the edge, by action:

| A | L+A+B | up | L+A | L | noop | L+B | R+A | R | R+B | R+A+B |
|---|---|---|---|---|---|---|---|---|---|---|
| -.05 | -.05 | -.12 | -.28 | -.31 | -.36 | -.36 | -.38 | -.59 | -.82 | -2.05 |

All actions except R+B and R+A+B are within 0.4 of each other, so any bonus of 1-2 reorders the whole regime.

## 4. Offline effect of E1a, E1b, E1c (task 4)

Method (`s10_hidden.py`, `s11_edits.py`, `s14`, `s15`, `s17`, `s18`): hidden activations recomputed in float32 for the 13053
rebuilt rows with `forward()` (max |dQ| vs recorded 4e-5; argmax agreement 100%). The edits only change W9 and b9. "Regime"
means the base Qmax. Rows include the 5% random rows, since the argmax is what the edit changes.

**Value readout.** v = m.h has median -1.1 in the low regime (p5 -1.7, p95 1.8), 21.2 in mid (3.8-43.9), and 89.1 in high
(49.3-106.4). The E1a/E1b bonus 3(1 - v/90) is therefore 3.0 in low, 1.5-2.9 in mid, and -0.55 to +1.36 in high (median
0.03); it turns negative when v > 90.

**Fraction of rows whose argmax changes:**

| | low (Qmax <= 5) | mid (5-50) | high (> 50) | all |
|---|---|---|---|---|
| E1a | 8759/10526 = **83.2%** | 104/553 = 18.8% | 85/1974 = **4.3%** | 68.6% |
| E1b | 10363/10526 = **98.5%** | 225/553 = 40.7% | 156/1974 = **7.9%** | 82.3% |
| E1c | 10368/10526 = **98.5%** | 184/553 = 33.3% | 41/1974 = **2.1%** | 81.2% |

Changed / total by sub-situation:

| edit, regime | pipe | edge | retreat-move | death | other |
|---|---|---|---|---|---|
| E1a low | 83/222 | 8132/9306 | 517/854 | 20/63 | 7/81 |
| E1a mid | 14/111 | 0/5 | 21/99 | 15/51 | 54/287 |
| E1a high | 0/30 | - | 0/2 | 9/136 | 76/1806 |
| E1b low | 193/222 | 9297/9306 | 777/854 | 51/63 | 45/81 |
| E1b mid | 44/111 | 5/5 | 56/99 | 14/51 | 106/287 |
| E1b high | 0/30 | - | 0/2 | 9/136 | 147/1806 |
| E1c low | 215/222 | 9246/9306 | 769/854 | 57/63 | 81/81 |
| E1c mid | 36/111 | 0/5 | 33/99 | 4/51 | 111/287 |
| E1c high | 0/30 | - | 0/2 | 1/136 | 40/1806 |

**New action histograms** (argmax over all 13053 rebuilt rows):

| | noop | R | R+A | R+B | R+A+B | A | L | L+A | L+B | L+A+B | down | up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 308 | 3 | 578 | 705 | 1080 | 4020 | 49 | 213 | 88 | 5071 | 12 | 926 |
| E1a | 280 | 3 | 336 | 604 | **9978** | 116 | 43 | 159 | 32 | 1435 | 5 | 62 |
| E1b | 237 | 3 | 251 | **11365** | 803 | 49 | 20 | 148 | 26 | 113 | 2 | 36 |
| E1c | 308 | 2 | 241 | 584 | **11673** | 24 | 19 | 131 | 21 | 6 | 3 | 41 |

Low regime only:
- **E1a:** R+A+B 8912, L+A+B 1401, R+A 91, A 40, L 22, up 20, L+A 18, R+B 13, L+B 8, down 1; median new margin 1.00 (p10
  0.15). Pipe: R+A+B 90, R+A 62, L+A+B 58, A 12. Edge: R+A+B 8192, L+A+B 1110. Low rows left unchanged sit mostly in ep 3
  (527), 28 (236), 4 (217), 15 (200), 24 (110).
- **E1b:** R+B 10436, L+A+B 83, L+A 6, A 1; median margin 2.22.
- **E1c:** R+A+B 10521, R+B 3, L+A+B 2; median margin 18.1 (p10 15.2), because the u349/u367 weight change scales with their
  large activations.

**Effect on whether A is held** (A state = previous recorded action):

| | E1a | E1b | E1c |
|---|---|---|---|
| low: fresh A press added | 533 | 0 | 582 |
| low: A kept held where base released it | 444 | 0 | 456 |
| low: held A released | 0 | 8681 | 0 |
| low: fresh A press removed | 0 | 714 | 0 |
| argmax changes between consecutive rows, edge (base 22%) | 9.6% | 0% | 0% |
| same, pipe base (base 24%) | 49%, but only among A-actions | 18% | 0% |

E1b also releases a held A in 141 mid rows, 48 of them at a pipe block point. Some are rising jumps: ep 20 pos 84, x 721
(R+A+B -> R+B, with Qmax 14 -> 106 on the next row), ep 3 pos 39, x 432 (Qmax 48 -> 85), ep 10 pos 256-258.

**Recorded escapes from a pipe-base stall** (`s15_escapes.py`; at least 2 decisions at the base, then passed). There are 13 in
the baseline: 7 with a policy release (R+B x6, L x1) followed by a policy press, 6 with a random release followed by a
policy press.

The clean example is ep 5. Mario spends 41 decisions at the base, mostly R+A. Then comes a **policy R+B** at pos 134 (a
flicker: 2.33 vs R+A 2.22) and a **policy R+A** at pos 135. The jump starts, R+A+B is held for 8 decisions, and Q goes 16 ->
96.

At the release and press rows, **E1a** turns the policy release into R+A+B in 6 games (5, 6, 17 x2, 18, 22), **E1c** in all
7, and **E1b** turns all 12 policy presses into R+B.

During the rises themselves, E1a and E1c keep R+A+B. E1b flips a few low-Q rise rows to R+B, which would cut those jumps
short: ep 18 pos 97 (Qmax 4.5), ep 26 pos 162-163. Some edited argmaxes also change earlier in the approach, so these replays
are only indicative.

**Every changed row with Qmax > 50.** Format `ep:x:old gap`; `*` marks a row that was a random action in the game. The full
list is also in `edits_changed_qmax50.txt`.
- **E1a (85)**, by x: 0-200: 15, 200-440: 5, 440-600: 20, 600-700: 21, 700-900: 11, >900: 13. All old gaps are <= 1.27.
  - RB>RAB 31: 2:1599:.04 2:1694:.32 5:402:.16 5:446:.26 6:449:.60 6:604:.58 9:486:.18 9:624:.58 9:811:.82 10:172:.06 10:790:.71 12:465:.13 14:480:.17 14:503:.35 15:527:.55* 17:609:.25* 17:769:.73 17:787:.00 17:817:.61 17:1084:.35 17:1408:.19 19:517:.27 19:621:.12 21:459:.83 21:507:.55 22:603:.48 23:444:.51 24:619:.15 26:1122:1.00 28:479:.23 28:514:.03
  - RAB>RB 16 (v > 90, negative bonus): 1:126:.22 2:975:.12 2:1156:.09 2:1325:.49 5:95:.34 6:82:.07 9:1000:.41 12:1117:.48* 16:139:.12 17:154:.21 17:1159:.10 17:1266:.72 19:241:.19 21:120:.19 22:137:.07 29:123:.01
  - noop>RAB 13: 5:662:.36 9:643:.69 12:609:.09 13:648:.44 14:647:.44 17:644:.11 21:647:.06 23:648:.08 25:500:.20 25:641:.46 26:643:.14 26:650:1.27 28:639:.36
  - RA>RAB 5: 4:546:.21 8:254:.24 20:552:.19 24:552:.38* 25:560:.37
  - other 20: up>RAB 2:625:.20 2:810:.52 5:835:.40; LB>RAB 5:416:.02 12:848:.10 17:890:.48; L>RAB 17:652:.36 26:628:.41; LA>RAB 18:772:.13 24:777:.40; A>RAB 22:549:.09; RAB>A 5:119:.43 15:125:.00; RAB>RA 22:149:.25 25:150:.16; RAB>R 9:1191:.11; RAB>noop 13:157:.25; RAB>LA 17:385:.05; RAB>LB 20:149:.17; RAB>up 26:449:.11
- **E1b (156)**, by x: 0-200: 53 (many at the start screen), 200-440: 23, 440-600: 24, 600-700: 32, 700-900: 18, >900: 6.
  All old gaps are <= 1.43.
  - RAB>RB 50: 1:640:.63 2:644:.94 2:650:.02 2:819:.33 3:466:.19 4:442:.41 4:663:.60 5:823:.92 6:504:.37 6:528:.65 9:497:.06 9:531:.36 9:822:.50 10:111:1.00* 10:206:.24 10:619:.38 10:629:.89 10:797:.08 12:458:.43 12:482:.34 12:505:.58 12:517:.53 12:529:.54 12:602:.20 12:636:1.27 12:643:1.26 12:802:.11 12:836:1.01 12:1226:.67 14:623:.56 15:640:.72 17:770:.04 17:776:.67 17:1021:.30 18:825:.61 21:455:.06 21:465:.58 21:500:.64 21:529:.76 21:828:.34 22:633:.98 23:478:.32 23:639:.94 24:647:.53 24:804:.53 26:603:.01 26:608:.20 28:422:1.43 28:465:.17 28:500:.46
  - noop>RB 48: 0:93:.92* 1:631:.53 2:0:1.13 2:0:1.17 2:0:1.27 2:0:1.18 2:0:1.20 2:0:1.41 2:1:1.41 2:1:1.01 2:13:.34 4:639:.54 5:24:1.07 5:32:.01 5:34:.24 5:662:.43 6:33:.10 10:98:.11 10:101:.31 12:609:.80 13:630:.38 13:648:1.15 15:33:.08 16:34:.22 18:786:.08 19:660:.99 21:3:1.16 21:3:1.17* 21:2:.18 21:8:.39 21:12:.57 21:14:.09* 21:35:.07 21:493:.22 22:30:.01 22:34:.21 22:647:1.25 23:630:.32 23:648:.98 25:25:.22 25:500:.36 25:641:.63 26:2:1.31 26:2:1.01* 26:9:.41 26:13:.46 26:643:.47 26:650:1.26
  - RB>RAB 20 (v > 90): 1:103:.34 2:95:.02 4:97:.50 13:100:.10 15:101:.45 16:127:.33 17:82:.28 17:94:.38 17:1135:.35 17:1276:.34 19:100:.47 20:329:.61 21:97:.39 21:131:.10 22:101:.51 22:113:.04 23:394:.12 25:102:.43 25:394:.16 26:101:.40*
  - RB>noop 15: 1:352:.10 2:358:.37 3:104:.44 3:354:.10 9:1214:.06 12:359:.09 14:104:.43 14:343:.18 20:425:.10 21:370:.12 23:361:.09 23:382:.28 25:126:.14 28:98:.41 28:370:.02
  - other 23: up>RB 2:810:.39 18:625:.63 21:814:.85 26:801:.08 26:810:.42 26:820:.55 28:451:.18; A>RB 3:444:.06 13:526:1.05 23:525:.42; LA>RB 17:767:.49 28:630:.32; RB>RA 4:369:.13 24:375:.24; RB>L 13:411:.06 18:415:.14; RB>LA 3:342:.10; RA>RB 5:409:.50; LB>RB 5:416:.82; RB>up 15:209:.11; L>RB 17:652:.88; dn>RB 17:1070:.10*; RB>R 19:66:.13
- **E1c (41)**, by x: 440-600: 24 (the approach to pipe 2), 700-900: 11, >900: 6. Old gaps are up to 3.94. Pressing A
  earlier than the base did in the approach to pipe 2 cannot be judged offline.
  - RB>RAB 25: 1:514:1.68 9:520:1.20 12:473:2.65 12:949:1.21 12:951:2.02 12:968:3.01 12:976:.69 13:514:1.46 14:515:1.13 14:527:1.39 15:515:3.36 15:527:.55* 17:769:.73 17:773:2.23* 17:781:.81 17:787:.00 19:517:.27 21:459:.83 21:521:1.27 23:513:1.85 25:512:.98 25:524:2.05 25:536:1.61 26:1122:1.00 28:514:.03
  - A>RAB 6: 1:526:3.94 6:540:3.08 9:509:1.28 13:526:3.76 22:549:.09 23:525:2.46
  - LA>RAB 4: 17:765:1.21 18:772:.13 18:777:2.41 24:777:.40
  - RA>RAB 3: 9:954:2.82* 14:551:.82 25:560:.37
  - LB>RAB 3: 12:848:.10 17:890:.48 24:880:1.58

## 5. Which action the low regime SHOULD prefer (task 5)

**Constraints.**
- A jump needs one decision without A, then A pressed and held. Rising states hold R+A+B well: in ep 5 pos 136-142 R+A+B
  beats R+B by 5.0-16.7, and all 4 recorded standing jumps at pipes 3 and 4 cleared (ep 5, 18, 24, 17).
- The stuck frames are nearly static: d3 median 0.31 at the edge (98% of rows under 0.5) and 0.41 at the base. The base
  network's alternation therefore comes only from near-ties flickering (22-24% of rows) and from the 5% random actions:
  a non-A action with probability 0.05 x 7/12 = 2.9% per decision, an A-action with 0.05 x 5/12 = 2.1% (rightward: 0.8%).
- Whether A is currently held is invisible in a standing frame, so no single static choice can be right at both steps of a
  jump.

**Per sub-situation:**
- **(i) pipe base, settled: R+A+B.**
  - If A was released on the way in, this press starts a full rightward running jump at once.
  - If A is still held, the expected wait is about 1/0.029 = 34 decisions until a random non-A action releases it; the next
    decision's R+A+B then starts the jump.
  - R+A (59% today) does the same without B. The real problem today is the release, not the choice of A-action.
  - Keep a non-A right action (R+B or R) within a few tenths of R+A+B here if possible: in the baseline that kind of flicker
    produced the policy releases in 7 of 13 escapes. E1c removes it completely (margin 18).
  - Avoid L+A+B here (26% today): it starts the retreat.
- **(iv) arriving / falling beside the pipe ("other", plus the first pipe rows while d3 > 1.5): R+B, or R.** This releases A
  before Mario lands, so the settled-state R+A+B becomes a real press. Today this state picks L+A+B 74% of the time, which
  holds A and starts the retreat. R+A+B's gap is largest here (8.7), driven by u349, u367 and u322, which are strongest
  while Mario is low beside the pipe.
- **(ii) retreat / left edge: R+B.**
  - Run right with A released, so Mario reaches the base ready to jump.
  - R+A+B also gets him out of the loop, but it spends the jump at the edge (if A happened to be free) and arrives at the
    base with A held. With E1a/E1c it is "go back and wait about 34 decisions for a random release".
  - L+A+B, A and up (99% today) keep him there forever: 5 of 30 games.
  - Today's features separate edge from base only in degree (u463 about 2x, u335 and u367 about 1.5x higher at the base;
    section 2). A preference keyed to the shared low units cannot give R+B at the edge and R+A+B at the base.
- **(iii) last 10 decisions before a death: no single action.** Most of these deaths follow from being stuck with A held: a
  Goomba walks in while A is pressed 9-10 times (ep 5, 21, 22). The rest are already decided (pits with Q < 0, the first
  Goomba with 1 low row). Getting out of (i)/(ii) quickly reduces this exposure. Within the window an approaching enemy
  needs release then press; the frames do change here (the enemy moves), so the network could in principle alternate.

**Overall.** None of E1a/E1b/E1c gives the R+B -> R+A+B sequence, because each applies one action to all low states. I expect
(not measured) that they still beat the baseline in the 5 loop games: they replace a loop that never ends with a wait at the
pipe base for a random action. The cost is fewer self-made escapes in the stalls the baseline already escaped (13 games),
plus the mid/high changes in section 4. Of the three, E1b is the riskiest for jump height (it releases held A in 141 mid
rows, including rises) and E1c for jump timing (pipe-2 approach, old gaps up to 3.9).

## 6. Caveats

- Section 4 counts argmax changes on recorded states. With edited weights the trajectories differ (for example, the run
  back from the edge to the pipe has no recorded states), so this is not a prediction of the score.
- The sub-situation thresholds (6 px pipe window, 12 px retreat gap, 8 px edge, 10-decision window) are heuristic.
- Mario's screen x depends on the pipe detector. 9 low rows (x 302-303, 1121-1122, 1410) and 236 non-low rows in x 400-1000
  have no estimate.
- In H1, distance to the pipe, Mario's height and scrolling are partly confounded. The clearance sequences (ep 5, 6, 17, 18,
  24) are the cleanest evidence that height matters and scrolling does not.
- Some samples are small: 27 pipe-4 base rows, 63 death-window rows, 13 escapes; the escape replays ignore that earlier
  decisions would also have changed. Section 3 uses recorded float16 hidden (argmax agreement 99.85%), section 4 exact float32.

## 7. Files (all in `work/analysis/low-regime/`)

- Labels and geometry: `lr_common.py` (loading, labels); `s1_overview.py`, `s2_partition.py`, `s4_units.py` -> `sub.npy`;
  `s3_geometry.py` -> `geometry.npz` (d3/g3/s3 static-ness, pipe columns, screen-left, Mario's screen x, pipe distance).
- Units: `s5_first_drop.py` (first low decision), `s6_unit_hyp.py` (H1-H3), `s7_clearances.py` (+ `.txt`),
  `s12_spatial.py` (7x7 maps), `s13_unit_montage.py`, `s16_contrasts.py` (edge vs base).
- Behaviour and Q: `s8_stalls.py` (stalls, action shares, A-hold), `s9_decompose.py`.
- Edits: `s10_hidden.py` -> `hidden_exact.npz`; `s11_edits.py` (+ `.txt`, `edit_*_argmax.npy`, `edit_rows.npz`);
  `s14_edit_details.py`, `s15_escapes.py`, `s17_report_tables.py` -> `edits_changed_qmax50.txt`; `s18_midA.py`,
  `s19_variant.py`, `s20_checks.py`. Montage tools: `crops.py`, `mframes.py`.
- Images I looked at (`img/`): pipe-3 collapse `e3_60_84.png`, `crop_e3_62_74.png`, `crop2_e3_63_75.png`; Mario on pipe 2 at
  the edge `crop_e3_100_112.png`; pipe-4 collapse and retreat `crop_e24_270_294.png`; A-held stall and escape
  `crop_e5_128_146.png`; `first_drop_A.png`, `first_drop_B.png`, `units_A.png`, `units_B.png`.
