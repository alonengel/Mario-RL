# Step 2 — release A while coming down, and prefer the right-moving actions

Starts from step 1 (kept unchanged: ten "Mario is moving up" units vote for R+A / R+A+B).

## What step 1 showed (call 001, 1290; trial call 002, 1612)
Step 1 did what it was built for: jumps are now full length (Q of R+A+B about 50 above the rest while rising).
But it exposed the second half of the jump button problem. In this game a jump starts only when A goes from released
to pressed while Mario stands on something. The network presses A in about 40 % of the decisions in which Mario is
coming down, so he very often lands with A still held and cannot jump again. Typical death in both traces: full jump
over the second pipe, landing 1-2 tiles in front of the Goomba that walks between the pipes, A held, no jump
(11 of 30 games died at x 675-710 in call 001). Holding A while falling has no physical effect, so releasing it is free.

Trial call 002 added one new unit for "coming down near the ground" (six conv features) and scored 1612 with 3 flags;
in the recorded states A dropped from 38 % to 0 % in the row above the ground. Two problems of that trial unit:
- it only covered landings on the ground, not on stairs or pipes: 5 games died in the pit inside the second
  staircase (x 2466) after landing on the top step with A held;
- some of its features (channel 12 at cell (4,3), channel 63 at (3,4)) also respond to a completely motionless
  picture of a staircase next to Mario. A unit that removes A in a motionless picture would block jumping there for
  ever, so those features must not be used.

## Edit A: two new units in unused hidden slots (units 0 and 1; their old weights were never active)
I looked for conv-3 features that (1) fire when Mario, in screen column 7 (where he is while the screen scrolls),
moved down during the last decision, (2) stay silent while he moves up, and (3) are silent in all 554 recorded
stacks whose four maps are identical. Statistics on 15 719 recorded states of calls 000-002:

| feature (channel @ cell) | falling, row above ground | touching down | rising | motionless picture |
|---|---|---|---|---|
| 11 @ (5,3) | 0.80 | 0.56 | 0.04 | 0.000 |
| 42 @ (5,4) | 0.70 | 0.42 | 0.02 | 0.000 |
| 61 @ (2,3) | rows 5-7: 0.91 / 0.96 / 0.64 | - | 0.02 | 0.000 |
| 20 @ (2,4) | row 5: 1.00, row 6: 0.46 | - | 0.005 | 0.005 |
| 8 @ (2,3)  | rows 6-8: 0.88 / 0.75 / 0.48 | - | 0.03 | 0.005 |

- unit 0 ("low") = ReLU(ch11@(5,3) + ch42@(5,4) - 0.5), output weight -8 on the five A-actions (2, 4, 5, 7, 9).
  Active in 89 % of "coming down in the row above the ground" states (mean 1.9 -> about -15 on A),
  66 % of touch-down states, 2 % of rising states, 0 % of motionless pictures, 0 % when standing on the ground.
- unit 1 ("high") = ReLU(ch61@(2,3) + ch20@(2,4) + ch8@(2,3) - 0.5), output weight -4 on the A-actions.
  Active in 86 % of falling states 3-4 rows above the ground (mean 3.4 -> about -14), 72 % of landings on stairs
  or pipes, 0-9 % of rising states (where the step-1 bonus is larger than its penalty).
Both units read no other input and feed only the A-actions; all other hidden units are untouched.

Recomputed on the recorded states with the full step-2 network: A is greedy in 5 % (was 35 %) of the states in the row
above the ground, 16 % (was 56 %) of landings on stairs/pipes, 98 % of early rising states (unchanged from step 1).
When a Goomba is directly next to Mario at touch-down the network's own preference for A (+10..20) still wins over
unit 0, which is intended: at that distance an immediate jump is the only chance.

## Edit B: 8.bias, prefer moving right
In the recorded states a left action is greedy in 9-15 % of decisions, by a small margin over the best right-moving
action (median 0.4-0.7, 90th percentile 2.3); half of these are at walls, 43 % are in states where all Q values are
below 10 (the network has no opinion), only 3 % have an enemy within 3 tiles. Near the last staircase the Q values
are all about 0-1 and "left" wins by a few tenths: Mario walks back to the left screen edge and stays there until the
2000-decision limit (2 games in call 002, 1 in the baseline). The level never requires moving left.
Edit: bias -2.0 for the four left actions (6-9) and -1.5 for noop, A alone, down, up (0, 5, 10, 11). Jumps at pit
edges and next to enemies, where the network prefers A by 5-20, are not affected; they turn into R+A / R+A+B at most.
On the recorded states the greedy action becomes a right-moving one in 96 % (was 74 %); in all motionless stacks it
is a right-moving action.

## What I expect
- Fewer deaths right after landing (pipe-2 Goomba, after the pits), fewer deaths in the staircase pit, no more games
  parked at the left screen edge. Score above the 1612 of the trial.
- Risks: Mario now runs right all the time, so every situation is met at higher speed; the release units only
  know screen column 7 (about two thirds of all decisions).
