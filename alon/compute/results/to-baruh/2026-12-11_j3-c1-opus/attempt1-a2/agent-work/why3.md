# Step 3: take off later at pit 1 so that a jump cut short by a random release still clears the pit

Built on step 2 (log/steps/02/network.npz, score 1350). Only units 59 and 76 (my two pit units) change.

## Why
- After step 2 every remaining pit death involves a random action. Most common: a random release (action 0)
  in the first decisions of the jump, which cuts the jump short.
- Jump physics (SMB, A held vs released): a jump released after k decisions flies about
  k=1: 42 px, k=2: 51, k=3: 60, k=4: 66, full: 84 px. Landing needs x >= far edge - 12.
  So with the far edge D px ahead at take-off, the jump survives only if A is held at least k(D) decisions:
  D=86 needs k>=6 (a random release in decisions 1-5 kills: ~12%), D=77: k>=4 (~7%),
  D=70: k>=3 (~5%), D=63: k>=2 (~2.5%). The latest safe take-off at pit 1 is D ~32 (x ~1104).
- In step 2 the pit-1 take-off is at D ~80-88 (median x 1052). Looking at the take-off decisions
  (trial call 005): column 6 of channel 40 is already 0 there and column 5 is 1.0-1.3, so unit 76
  (c5 + c4 - 3*c6) outvotes the wait unit. To wait longer, the 'go' unit must key on column 4
  (far edge ~55-70 px ahead), not column 5.

## The edit (cN = conv feature channel 40, row 6, column N)
- Unit 59 (wait): h = ReLU(c6 + 0.7*c5 - c4 - 0.3), Q1-Q0 += -8*h (unchanged output weights).
  It stays on while column 5 is strong and turns off as soon as column 4 (pit close) appears.
- Unit 76 (jump/hold): h = ReLU(c4 + c3 + 0.3*c5 - 2*c6 - 0.25), Q1-Q0 += +6*h
  (9.weight[0,76] = -3, [1,76] = +3). It is on when the far edge is ~35-70 px ahead: on the ground it makes
  Mario jump before the edge, in the air it keeps A held for the whole rise.
- Outside the pits these units stay at 0 (unit 76 > 0 in only 2 recorded states, max 0.07).
- Pit 2 changes little: its take-off is driven by the original network's strong Q1-Q0 (+5..+10) and unit 59
  still blocks the too-early take-offs (D > ~93).

## What I measured / expect
A trial of exactly this network (call 006) scored 1389.8 (step 2: 1349.6) and one game reached the flag.
Pit-1 take-off moved from median x 1052 (D 84) to median x 1064 (D 72); pit 2 from 1337 to 1340.
The three remaining pit-1 deaths all start with random actions (a random release at the 2nd jump decision,
random presses in the wait zone), none is a late take-off. Expected effect on new games: fewer deaths at
pit 1 from random releases (about 7% -> 4% per attempt), no change elsewhere.
