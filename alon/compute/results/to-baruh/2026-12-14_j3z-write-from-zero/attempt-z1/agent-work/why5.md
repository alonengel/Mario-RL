# Step 5 — land by the fall pattern; hold A for jumps that start on the stairs plateau

Step 4 scored 2429 (17/30 at the flag), the best so far. Its 13 deaths (call 004):

| where | games | what happened |
|---|---|---|
| x 2013 (pairs) | 3 | 2x a random release cut the jump, he stomped the 2nd Goomba, bounced, and the emergency press after the short bounce came before the touchdown (blocked A). 1x a random press on the last decision in the air. |
| x 691-698 (pipes 2-3) | 3 | 2x a random hop from the top of pipe 2, coming down 2 rows in the last decision in front of the Goomba; the emergency press again came before the touchdown. 1x random press on the no-A decision. |
| x 2469-2473 (stairs pit) | 2 | a random press on the plateau: the hop (A let go at once) comes down in the hole. |
| x 1410-1423 (3-wide pit) | 3 | the same random events as in step 3 (same games). |
| x 297, 1532 | 2 | random presses. |

## 1. When does a press right after landing work? (statistics, `work/landstat.py`)
For every recorded decision of calls 001-004 that was the first look with solid under Mario after a look without, and
where A was pressed, I counted whether a jump started, grouped by his rows in the 3 frames before:

| rows before (relative to the landing row) | jump started | did not |
|---|---|---|
| dropped exactly 1 row in the last decision, 2+ rows above two decisions ago | 159 | 4 |
| dropped 2 rows in the last decision | 8 | 19 |
| 1 row above for the last 2-3 decisions (bounce, hop over a step) | 10 | 4 |
| same row (moving onto a step / pipe top) | 3 | 7 |

So the fall pattern tells whether he has touched down. New landing rule (replaces LANDED and EM1), three veto units
(-100), each = "first look with solid under him" AND one bad sign, rows read linearly from the feet maps:
- `land_2rows` = ReLU(30*(air_prev - air) - 30 + (row3 - row2) - 1): dropped 2+ rows in the last decision
- `land_0rows` = ReLU(30*(air_prev - air) - 30 + 1 - (row3 - row2)): did not drop in the last decision
- `land_short` = ReLU(30*(air_prev - air) - 30 + 2 - (row3 - row1)): less than 2 rows in the last two decisions
With the good pattern nothing is vetoed, so a wall, pit or enemy rule can jump at once (97 % in the table); otherwise
one decision without A as in steps 1 and 3.
**RETRY(m)** (the old EM2, -200): he made a good landing a decision ago on the ground row with an enemy 1-3 columns
ahead, and still has solid under him -> that press failed (the 4 in 163, or A held by a random action): one decision
without A so that the next press works.

## 2. Jumps that start on the stairs plateau (2-wide pit behind it)
A hop there comes down in the hole, a full jump clears it (88 px). Step 3 forbade holding A above the plateau
(rows 0-5) because a hop from the 3rd step must not be stretched. Refined:
- `pat1(m)`: he stood in row 6 (the plateau) a decision ago, is in row 5 now, hole under him or 1-2 columns ahead
  -> hold A (a jump has just started on the plateau, planned or random).
- `pat2(m)`: in the air in rows 0-4 with the hole 1-2 columns ahead -> hold A.
The hop from the 3rd step lets A go in row 5 (nothing holds there, and he was not standing in row 6 before), and a
later press changes nothing, so it still ends on the plateau.

## 3. Random hop 3 columns before a 2-wide pit
`pa3(m)`: in the air in rows 7-10, hole 3 columns ahead and ground again at m+5 -> hold A: the hop would land on the
edge, the full jump clears a 2-wide hole. For the 3-wide pit the full jump from there is too short, so it stays out.

Everything else as step 4. 441 of 512 Linear units used.

## Check
`work/check5.py`: forward() equals the plain-numpy rules on the 31713 recorded stacks of calls 002-004 (max
difference 0). `work/whatif.py ... check5`: game 6 of call 004 (random press on the plateau, step 404): hold at steps
405-408; game 21 step 102 (2-row drop in front of the Goomba): no A, JUMP at 103; game 14 step 312 (bounce): no A,
JUMP at 313.

## Expectation
A few of the 8 landing/plateau deaths should go. The 3-wide pit deaths and the single random presses stay.
Guess: 2500-2800.
