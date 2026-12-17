# Step 4: two gates - hold A in the air next to a pipe (full jumps), release A when the "blocked" signal is very high (on the ground)

## Edit (only never-active units 0 and 1 are changed; everything else is base.npz)
S = sum of the pre-activations of the 5 "blocked" units 322, 349, 432, 379, 367 (found in step 1).
- unit 0 = ReLU(0.1 * (S - 30)) with W9[:, 0] = 0 except R +0.6, RA +0.8, RB +0.6, RAB +0.6
  (per unit of S above 30: R +0.06, RA +0.08, RB +0.06, RAB +0.06). "Blocked: go right, prefer keeping A held."
- unit 1 = ReLU(0.1 * (S - 70)) with W9[:, 1] = 0 except RB +2.4 (per unit of S above 70: RB +0.24). "Very blocked: release A."
Built exactly like the gate of step 3 (W7 row = 0.1 * sum of the 5 rows, bias = 0.1 * (sum of the 5 biases - threshold)).

## Why
Step 3 (885.9, best so far) kept step 1's pipe behaviour: A is released in 85-90% of the decisions when Mario is in the air
next to pipe 3, so most jumps are cut short (hops of about 47 px; the pipe needs about 66 px). Pipe 3 is then crossed only when a
random action happens to keep A held. In call 003 that took a median of 60 decisions, but 439, 422, 564 and 523 decisions
in games 4, 17, 18, 28, and 3 of those 4 games died just after pipe 3: the two Goombas between pipes 3 and 4 are then at
random places and Mario runs into them.

From the pictures (Mario's lowest row next to the pipe), S is clearly larger when Mario stands on the ground at pipe 3
(median 84, quartiles 75-90) than when he is in the air next to it (rows 56-64: median 60, 95th percentile 69).
The network's own preference for holding A over releasing it is also larger on the ground than in the air.
So a second threshold can do what one linear bonus could not:
- below S = 70 (in the air): RA gets the largest bonus, so A stays held and a jump goes to full height;
- above S = 70 (standing at the pipe): RB gets an extra bonus, so RA and RB are close and the choice changes
  with small changes in the picture (Mario's walking animation): release, then press = a new jump.

Measured on the recorded pipe states of calls 000-003 (by Mario's height):
- pipe 3: A released on the ground 29% (step 3: 19%), at rows 64-68 17% (step 3: 87%), in the air rows 56-64 0% (step 3: 90%).
- pipe 4: ground 79% (step 3: 48%), rows 64-68 62%, rows 56-64 19% (step 3: 91%).
- all pipe states choose a right move (100%); normal play (max Q >= 15): 13 of 7255 decisions change (all at x 600-920, near the pipes).
- At the step-2 deaths where the Goomba follows Mario to pipe 3, it releases A after 2-6 decisions (step 3: at once in 2 of 3 games, never in game 1).

## What I expect
Faster crossing of pipes 3 and 4 with full jumps, so fewer very long waits and fewer deaths right after pipe 3.
The Goomba-follow case at pipe 3 may be a little worse or better (later release, but then a full jump instead of a hop).
If the ground alternation does not happen, the fallback is a full jump after a random action (like step 2), never a trap.
Expected score around step 3 (885.9) or higher; noise about +-70.
