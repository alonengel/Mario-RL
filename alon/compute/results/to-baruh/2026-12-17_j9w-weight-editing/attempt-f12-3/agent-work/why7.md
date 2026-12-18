# Step 7 — undo step 6; no take-off between pipes 1 and 2 before x ~ 540

## What step 6 showed (call 006, score 908.1, down from 945.0)
Step 6 was wrong, and its reasoning file names the test that it failed ("if the five 'hold 4' games start
dying, the table is wrong and this step should be undone"): three of them (4, 10, 28) died between pipes 2 and 3,
and deaths there rose from 10 to 14.
- The unit did what it was built to do (A held to x ~ 648 in every flight). It just does not matter:
  I had assumed that the jump over pipe 2 starts at x ~ 563. It does not.
- I then measured Mario's height from the pictures (top row of the non-sky pixels in picture columns 35-43,
  rows 67-68 = standing). The jump over pipe 2 starts on the ground between pipe 1 and pipe 2, is always a full
  jump, and lands about 148 pixels after take-off. What differs between games is only WHERE he takes off:

| take-off x | lands at | step-5 games |
|---|---|---|
| 521-530 | 670-680, in front of the goomba | 5, 13, 15, 19, 21, 23: all died (28 survived once, died in step 6) |
| 540-545 | ~690, on the goomba (it is stomped) | 0, 12: passed |
| 561-580 | 710-725, beyond it | 3, 4, 10, 18, 22, 26: all passed |

  So the A presses at x 560-650 that I tuned in steps 5 and 6 happen in the air and do nothing. (The brake
  removal of step 5 still makes sense: a second brake shortens the flight.)
- The early take-offs happen right after Mario lands from pipe 1 (x 505-530), with a preference for A of only
  +0.2 to +3.0. The screen is not scrolling there, and the no-scroll level sigma is 10-14 on the ground at
  x 509-540 and reaches 15-18 at x 545-555, 18-25 at 555-576.
- One side effect of step 6 was good and was not understood when I made it: episodes 8 and 27 passed the first
  goomba for the first time, because the unit also fired early in the level and kept their first jump held.
  I do not keep it: it was an accident of these games, not a mechanism I have checked.

## The edit (built from base.npz; step 6's unit is not included)
Same as step 5, except the low bands on sigma = pre349 + pre322:
- new band: every A action loses 3.5 while sigma is in [9, 14.5] (ramps 8-9 and 14.5-15.5).
  On the ground between the pipes this forbids take-off until sigma passes 15, i.e. until x ~ 540-560.
- the re-arm band [1, 8] of step 4 is made shallower (2.6 instead of 3.5). It was cutting jumps on their second
  decision (sigma falls to 2-6 as the screen starts to scroll again; episodes 9 and 25 in step 5), which leaves
  Mario at the foot of pipe 2.

## What the trial of exactly this network showed (call 007, a `score` call: 969.9)
I scored it once before logging it, because step 6 had just failed.
- Take-offs before pipe 2 moved to x 538-566 in 11 games; none at 521-530 except episode 15, where a random
  action pressed A at 527 (it died, as the table says).
- Of the six "early take-off" games, five now pass (5, 13, 19, 21, 23); 28 dies (it brakes twice at x 612-623).
- Deaths between pipes 2 and 3: 10 (step 5) -> 6.
- Costs, seen in the same trace: episodes 6 and 17 walk slowly after pipe 2 with sigma 8-14, the new band
  forbids their hop over the goomba, and they die (they passed in step 5). Episode 0 dies at the first goomba
  again: with the shallower re-arm band it presses A at x 110 (a tie, +0.0) and repeats its old bad opening.
  I could not gate the band to "before pipe 2" only: that needs "sigma in the band AND unit 181 active", and a
  single ReLU layer cannot form that product from unbounded inputs (two attempts fired in wrong places offline).
- New at the top of the list: six games now die at the second pit (x ~1433) and four at the first pit.
  Both are the same fault as everywhere else: A pressed while still in the air, held on landing, no jump.

## What I expect from logging it
The same 969.9 (the test games are fixed and the game is deterministic), median 1122.
