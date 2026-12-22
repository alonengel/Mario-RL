# Step 4: hold A while rising - units chosen place by place

## What step 3 did (call 003, score 1088.37; step 2: 1602.47; baseline 1496.37)
Step 3 stopped the hold above row 6. The two things it was meant to repair did improve (nobody fell into pit 1,
2 of 2 arrivals crossed pit 3), but 20 of 30 games died at x 675-706, between pipes 2 and 3, all in the same
way: jump before pipe 2 at x 548-555, A held for rows 9, 8, 7, 6, released in row 5, landing at x 675-680 one
cell in front of the Goomba that walks there. In step 2 the same jump had a 5th decision with A (row 5 at
x 613-616); Mario then stays in row 5 for three more decisions and comes down at x 690-700 **on** the Goomba
(row 9 for three decisions = the bounce) or behind it. So at pipe 2 the 5th decision is needed, and the general
rule "let go above row 6" was wrong. Wrong prediction, clear cause.

## Where the 5th decision helps and where it hurts
I listed the states in which Mario has just risen into row 5 (calls 0, 2, 3) and looked at the units:

| place | holding A in row 5 | 141 | 469 | 289 | 254 | 46 | 118 |
|---|---|---|---|---|---|---|---|
| over pipe 2 (x 598-628), n=61 | needed (lands on the Goomba) | 1.00 | .23 | .02 | .03 | **.89** | **.85** |
| over pipe 3 (x 715-735), n=9 | useful | 1.00 | .22 | .44 | .67 | **.89** | .44 |
| over the 2nd staircase (x 2378-2402), n=20 | harmful (lands late on the top step, A down -> walks into pit 3) | .95 | **.50** | **.70** | .00 | .05 | .20 |

(on-rates; activations when on are 4-15). Units 46 and 118 are on while Mario rises through rows 5-6 and never
when he is not rising or higher than row 5 (95th percentile of the activation 0 in rows 1-4). Unit 141 is on at
all three places, so it cannot be used; in addition it is on with activation 8-14 whenever Mario is in rows 1-3,
rising or not - this is what kept A down at the top of the jump from pipe 4 in step 2 (8 deaths in pit 1).
Unit 254 has the same fault (rows 1-3, not rising: 75th percentile 6-10).

## The edit (from `base.npz`, `8.weight` only, 26 numbers)
- Rising group: **277, 503, 402, 318, 113** (rows 9-6) and **46, 118** (rows 5-6):
  `W8[right+A, right+A+B, A] += 0.6` for each.
- `W8[a, 426] -= 0.03` for the five A-actions, as in steps 2 and 3.
- Compared with step 2: 141, 254, 469, 289 are out, 46 and 118 are in. No veto through unit 141 any more.

## Check on recorded states (forward pass only, no game)
A pressed at the 5th rising decision: over pipe 2 0.82 (step 2: 0.95, step 3: 0.10, baseline 0.07); over the
second staircase 0.18 (step 2: 1.00, baseline 0.09); when Mario has just reached row 5 there: 0.11.
First four rising decisions before pipe 2: 1.00 0.99 0.98 0.93; pipe 3: 0.89 0.97 0.93 0.85; pipe 4:
0.92 0.94 0.88 0.82; pits 1 and 2 from the floor: 1.00 four times.
Rising in rows 1-4: 0.35 and not rising in rows 1-3: 0.40 (baseline 0.35 / 0.45; step 2: 0.84 / 0.91) - so the long
flight from the top of pipe 4 into pit 1 should be gone.
Weaker than step 2: the standing jump out of the valley between the stair pyramids (3rd / 4th decision 0.68 /
0.53 instead of 0.89 / 0.67) and the first staircase (0.70 / 0.43 instead of 1.00 / 0.96).

## What I expect
- x 675-706: back to the level of step 2 (about 5 deaths instead of 20), because the jump over pipe 2 gets its
  5th decision again in about 4 of 5 games.
- Pit 1: 0-2 deaths (step 2: 8). Pit 3: 1-2 deaths of those who arrive (step 2: 6 of 10).
- Risk: more games stuck in the valley at x 2206-2226 or at the last staircase, where step 2 was stronger.
- Score: above step 2; my guess is 1800-2100. If the Goomba place again costs more than 8 games the guess is
  wrong and the landing there depends on more than the 5th decision.
