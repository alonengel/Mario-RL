# Step 6 - unit 37 a little stronger: release A in the fall at x 1774 (Koopa zone)

Starts from step 5 (score 1801.7, 7 flags).

## What step 5 showed
* The two first-Goomba targets behaved as predicted: games 20 and 29 now release A in the fall at x 271-280, jump on
  landing, and get past (314 -> 2734 and 297 -> flag). Landings with A already held fell from 40 % to 28 %.
* The edit changed 62 decisions spread over the level, so most games diverged from step 4 somewhere, and after a
  divergence the fixed random actions hit different situations: 8 games went further, 12 less far. Example: the three
  new deaths in pit 2 (games 21, 22, 27) are all a random action forcing an early jump or cutting the jump, not a
  braking decision. So the total (+46) says little; the local checks are what I trust.
* Not fixed, as predicted: the fall at x 1774. In step 5 games 0, 1 and 25 take the jump at x 1727, come down at row 9
  at x 1768-1775 and prefer A there (margin now +1.3 / +2.1, was +6.8), land with A held and ask for left+A+B / A on
  the ground, which cannot start a jump. Games 0 and 25 die at x 1792-1795; game 1 is saved by a random action that
  happens to replace the A at x 1774, jumps on landing, and reaches the flag. Same state, opposite fate: the A in the
  fall is the fatal decision.

## The edit
`8.weight[a, 37]` a further -0.15 for the five A-actions (2, 4, 5, 7, 9); in total -0.35 against the baseline.
Unit 37 is at 17.4-17.8 in these falling states, so this takes another 2.6 off the A-actions there.

## What I expect
* Offline on the 8352 recorded decisions of step 5, 30 change (all A-action -> non-A): 20 in falling states, 2 at the
  apex, 2 just landed, 3 on the ground, 3 rising; the eight non-falling ones had margins of 0.00-0.91.
* The three target states flip to "up" (margins +1.3 -> -1.4, +2.1 -> -0.5 twice). The landing decisions right after
  still prefer A (+2.2 to +3.7), so with A released in the fall the jump over the Koopa should start, as it does for
  game 1.
* Cost: at x 883-887 before pipe 4 (games 19, 25) a jump start with margin 0.9 is delayed by one decision.
