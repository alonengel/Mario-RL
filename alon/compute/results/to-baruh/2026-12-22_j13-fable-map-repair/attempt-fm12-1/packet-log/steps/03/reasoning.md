# Step 3 - one weight: unit 438 must not brake before the second pit

Starts from `base.npz` again. Steps 1 and 2 are abandoned.

## What steps 1 and 2 taught me (scores 1254.8 and 1095.1 vs baseline 1496.4)
Both changed a whole class of decisions (all left actions, all A presses while advancing). That moved Mario off the
trajectories the network was trained on. Example: the baseline brakes once (left+B at x about 510-525) after pipe 1,
which makes its next jump a short hop onto pipe 2; from the top it jumps over the Goomba behind it. With braking
removed and jumps held longer (step 2) Mario clears pipe 2 in one arc and comes down exactly on that Goomba's side:
19 of 30 games died at x 675-697. So the trained trajectories must be left alone; I now change only decisions that I
can show to be fatal, at the place where they are fatal.

## The fatal decision at the second pit
Baseline: of 17 games that reach the pit (x 1376-1424), all that brake twice with left+B at x 1318-1340 lose so much
speed that the jump falls short: 4 of those 5 die at x 1409-1417. Games that brake once (12) or not at all (4) all
cross. In steps 1/2, where braking was suppressed, 14 of 17 crossings succeeded and the 3 failures were jumps forced
early by a random action.

Splitting Q[left+B] - Q[right+B] into its hidden-unit contributions at every place where the baseline brakes
(x 150-260, 495-540, 1000-1060, 1300-1345, 1440-1500) shows the same generic units everywhere (111, 255, 38, 468, 494
...) plus one unit that contributes only before the second pit: unit 438 adds +2.24 there and exactly 0.00 in the
other four zones. It is on (2-11) in precisely the decisions where left+B wins at the pit, and without its
contribution (0.424 per unit of activation) right+B would win in all but one of the 18 braking decisions.
Its output weights are odd: -0.076 for right+B but +0.35 for left+B.

## The edit
`8.weight[8, 438]`: +0.348 -> -0.5. One number. Unit 438 now speaks against left+B instead of for it.

## What I expect
* Offline on all 9290 recorded baseline decisions only 19 change: the 17 left+B before the second pit become
  right+B / right (one becomes "down"), and two mid-air left+B at x about 650 (games 15 and 27, above the gap between
  pipes 2 and 3) become right+A(+B).
* Nothing else changes, so the level up to x 1300 is played as in the baseline. Deaths in the pit at x about 1410
  should mostly disappear; that was 4 of 30 games, each of which then has a good chance to go on (games that got past
  the pit averaged x about 2300). Expected gain about +100 on the mean, small against the noise of 30 games.
