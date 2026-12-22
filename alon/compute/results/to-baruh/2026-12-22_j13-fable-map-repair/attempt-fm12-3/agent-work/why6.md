# Step 6 — make the jump at the edge of a pit certain

Starts from step 5 (2257.1, 13 flags). Changes 4 numbers in 8.weight; nothing else.

## What step 5 showed (call 007)
- The new "pit further ahead" unit did its job: only 1 game died in the pit of the second staircase (9 in call 006).
- The largest remaining cluster is the second pit: 4 deaths at x 1433-1434. Three of them (games 6, 23, 29) are the
  same event: Mario runs on the ground, reaches the last tile before the pit (x 1359-1362, pit in the next map
  column), and the greedy action is "R+B" - no jump. One decision later he is over the pit.
  The other 22 games that pass this point choose R+A, R+A+B or A at exactly the same place.
- The Q values at that decision are a coin flip. Best A-action minus best action without A over the 40 recorded
  "pit in the next column" decisions: minimum -3.8, 10th percentile -0.2, median +8.
  The decision hangs on unit 482 (output weights favour jumping, +0.42): it is 14-18 in the games that jump and 7-12
  in the three that do not ("R+B 108.2, R+A+B 105.8").

## What the network already knows
Two other hidden units fire strongly whenever a pit is 1-2 columns ahead, on the ground and in the air, but their
output weights do not distinguish A from no A (jump contrast -0.04 and -0.01), so they have no say:

| unit | mean at the pit edge (min) | pit 2 columns ahead | on the ground, no pit: share > 2 | in the air, no pit: share > 2 |
|---|---|---|---|---|
| 462 | 14.0 (4.5) | 9.1 | 0.08 | 0.04 |
| 263 | 10.5 (2.4) | 6.4 | 0.02 | 0.12 |

In the three no-jump decisions they are 13.0 + 10.3, 10.6 + 12.4 and 10.8 + 9.2.

## The edit
8.weight[R+A, 462] += 0.3, 8.weight[R+A+B, 462] += 0.3, the same for unit 263.
At the pit edge this adds about +7 (at least +6 in the three failed decisions, whose deficit was 2.4-3.8) to the two
"jump to the right" actions.

Recomputed on the recorded step-5 states with the whole network:
- pit in the next column, on the ground: an A-action is greedy in 100 % (was 90 %), and it is R+A or R+A+B in 100 %
  (was 75 %; the rest were "A" alone or "L+A+B").
- pit two columns ahead: 40 % (was 11 %) - a take-off 1-2 tiles before the edge, which a full running jump clears;
  three and four columns ahead: 4 % and 0 % (the step-5 unit keeps those quiet).
- no pit: A greedy on the ground 34.6 % -> 35.2 %, while falling in the three rows above the ground 12.4 % -> 13.8 %.
  0.9 % of all recorded decisions change.

## What I expect
The three "ran over the edge" deaths per 30 games disappear at both ordinary pits; everything else stays as in step 5.
Risk: the small rise of A while falling (these units are also weakly active between the pipes).
