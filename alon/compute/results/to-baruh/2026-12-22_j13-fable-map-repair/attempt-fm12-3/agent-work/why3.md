# Step 3 — hold A through the upper half of a jump; release units for screen columns 7-9

Starts from step 2 (1961.8). Changes three things; everything else is identical to step 2.

## What the step-2 traces showed (calls 003 and 004)
1. **One spot decides a third of the games.** 7 of 30 games in call 003 and 12 of 30 in trial call 004 died at
   x 675-700, at the Goomba behind the second pipe. Decision-by-decision comparison of victims and survivors:
   both take off at the same place; the survivors keep A for one or two decisions longer, stay at row 5 for three
   decisions and come down on top of the Goomba or behind it; the victims stop holding A at x ~ 605 when Mario is in
   row 6 right above the pipe, peak one row lower and land one tile in front of the Goomba.
   At that decision the Q values are "R 67.9, R+A+B 67.2": the step-1 bonus is only +5 there, because of the ten
   "rising" units only the three weakly weighted ones (158, 95, 469) fire 4-5 rows above the ground.
   So the jump is cut by a margin of 0.7. The same weakness exists everywhere in the upper half of a jump
   (A held in 87 % of rising decisions in row 5, 80 % above).
2. **Mario is no longer in screen column 7.** Since he runs all the time he sits in column 8 for 60-70 % of the
   decisions after x = 900 and in columns 9-10 near the end. The step-2 "low" release unit contains channel 42 at
   cell (5,4), which also fires weakly in 36 % of the decisions in which Mario just stands or runs on the ground in
   column 8 (a small but unwanted push against jumping there).
3. **The "high" release unit fires in a motionless picture** on the upper steps of the last staircase
   (Mario at (5,7) or (4,7) with the next step directly ahead; 133 decisions without a jump in one game), and with
   weight -4 it overrides the network's wish to jump at the moment Mario touches down on the two-tile top of the second
   staircase (network: R+A+B +7.6 over R+B, unit: -12). 9 of the 15 games that reached that staircase walked off the
   top step into the pit.

## Edit A — new unit 3: "moving up, 3 to 6 rows above the ground" -> hold A
Looked for conv-3 features that are on when Mario's row decreased during the last decision and he is now in rows
4-7, in screen column 7 or 8. Channel 11 turned out to be the network's feature for this (the same channel one cell
row lower is the "coming down just above the ground" feature used in step 2):

| feature | rising into row | P(active) col 7 / col 8 | falling | standing on ground | frozen standing maps |
|---|---|---|---|---|---|
| 11 @ (3,3) | 7 | 0.99 / 0.82 | 0.06 | 0.005 | 0.015 |
| 11 @ (3,4) | 7 (col 8: 6-8) | 0.86 / 1.00 | 0.06 | 0.004 | 0.012 |
| 54 @ (3,3) | 6 | 0.99 / - | 0.09 | 0.02 | 0.03 |
| 11 @ (2,4) | 5 (col 8: 4-6) | 1.00 / 1.00 | 0.02 | 0.01 | 0.009 |
| 37 @ (2,3), 54 @ (2,3) | 5, 4 | 0.97, 0.81-0.90 / - | 0.03-0.05 | 0.000 | 0.000 |
| 38 @ (2,4), 11 @ (1,4) | 4 | 0.99 / 0.92 | 0.01 | 0.00-0.01 | 0.00-0.02 |

unit 3 = ReLU(sum of these eight features - 1.0), output weight +5 on R+A (2) and R+A+B (4).
On 40 000 recorded states: active in 99-100 % of rising decisions in rows 5-7 in columns 7 and 8 (mean activation
1.8-4.2, i.e. +9..+21), 68-88 % in rows <= 4, 52-98 % in column 9; active in 0 % of standing-on-ground states,
0 % of falling states in the two rows above the ground, 10-23 % of falling states higher up (harmless: the release
units act lower down), 22 of 1302 frozen standing maps.

## Edit B — "low" release unit re-wired (unit 0)
ReLU(ch11@(5,3) + ch11@(5,4) + 0.5*ch42@(5,4) - 0.7), weight -8 on the A-actions (was ch11@(5,3) + ch42@(5,4) - 0.5).
ch11@(5,4) is the column-8 twin of ch11@(5,3). Active when coming down in the row above the ground in 86 % (col 7),
86 % (col 8), 76 % (col 9) of the cases, at touch-down 58 / 79 / 76 %, and now also two rows above the ground (67 %);
active while standing on the ground in 1 % (col 7) and 13 % with mean activation 0.05 (col 8; was 36 % / 0.22);
never active in a frozen standing map that has a wall directly ahead.

## Edit C — "high" release unit weakened (unit 1): output weight -4 -> -2
Keeps releasing A during falls higher up (activation 3-6 there, the network's preference between A and no A in the
air is within +-2), but no longer overrides a clear wish to jump at touch-down on a narrow ledge.
Its motionless false alarm on the last staircase remains (not solved in this step).

## What I expect
- Jumps reach full height everywhere, so the flight over the second pipe ends on or behind the Goomba instead of in
  front of it: far fewer deaths at x 675-700.
- About half of the top-of-staircase deaths avoided (the jump at touch-down works only if Mario has already landed when
  the decision is taken).
- Risks: every jump is now longer; new systematic landing spots can appear (pits, the Goomba pairs further on).
