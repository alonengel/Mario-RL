# Step 1 - first hand-written network (work/design1.py -> work/try1.npz)

## What I learned before writing it (baseline call 000, hold-right only, score 353.8)
- Ground = rows 11-12, Mario stands in row 10, almost always column 7 (column 8 now and then after he bumped a pipe,
  columns 3-6 only in the first 150 px). So the rules must be written relative to Mario's own cell, not to column 7.
- 24 of 30 games die at x = 297: the first Goomba walks into him. The others get stuck at the 3-high pipe (x = 594).
- Walking speed 7 px per decision. One decision of A = a hop that peaks 2 cells up and lasts 6 decisions.
  Two decisions of A from a standstill already put him on the 3-high pipe.

## How the network is organised (all weights are 0, +-1 or +-20; nothing fitted)
- conv 1 = 7 local detectors: S (solid now), E (enemy now), PIT (no ground in this column, read in row 12),
  L ("solid to my right, nothing below me"), and three detectors that are 1 only at Mario's own cell:
  - GJ "may start a jump": Mario here + solid under him + he was in this row one decision ago
    + he was not one row lower 2 or 3 decisions ago.
  - AHa / AHb "in the air and rose one row during the last / the one-before-last decision".
- conv 3 = copy only. Each map is carried by 4 channels (row parity x column parity), each with a single 1 in its
  kernel, so Linear 6 sees 6 maps at full 13 x 16 resolution despite the stride of 2.
- Linear 6 = 242 "gated rule units": for each Mario cell (rows 0-10, columns 2-12) a PRESS unit and a HOLD unit,
  unit = ReLU(20*(gate at that cell - 1) + sum of reasons read at fixed offsets from that cell).
  It is 0 unless Mario is in that cell and at least one reason is present.
- Linear 8: Q[1] = sum of the units - 0.5, Q[0] = 0. So A is pressed exactly when one rule fires.

## The rules
PRESS (gate GJ, i.e. only when really standing): solid in the next cell of my row (wall, pipe, stair step);
or an enemy 1 or 2 cells ahead in my row; or no ground in the next column (pit edge).
HOLD (gate AH, i.e. only while still rising): the wall is still at my height; or the wall top is just below me and
the floor is far below (a pipe: keep rising to full height; a single stair step: do not);
or an enemy is in the 4 columns x 5 rows ahead/below me; or the column under me or the next one has no ground.
Everything else, in particular falling, gives action 0.

## Why these choices
- A jump only starts on a fresh press, so A must be released before every landing. HOLD is only possible while
  rising, so every fall is a row of 0s. GJ refuses to press for the decisions right after he climbed a row
  (he may have landed with A still down); that costs at most 2 decisions on a stair step.
- GJ needs "same row one decision ago" because a falling Mario is in the cell above the ground for up to one
  decision before he lands; pressing then would leave A held and swallow the real jump.
- Enemy trigger at 1-2 cells, not 3: closing speed is 9 px per decision, so the press comes 8-13 frames before
  contact, when he is already 30+ px up; a later trigger also works under the low blocks where a jump is cut short.
- Pit trigger only at the last ground cell, and hold all the way: the pits are 2 and 3 cells wide.
- Stairs are climbed with one-decision hops so that he does not fly off the top of the second staircase into the pit
  behind it; pipes get the full jump because a 4-high pipe needs nearly all of it.

## What I expect
The first Goomba and the first pipes should be passed in most games. I expect deaths mainly where he lands next to
a Goomba between the pipes (x 650-900), and unknowns at the pits (x 1104, 1376) and the staircases (x 2150-2500).
Guess: mean x somewhere around 1200-1800, a few early deaths, perhaps a few finishes.
The trace of this call is the real purpose: it gives the full-hold jump trajectories and the places that kill him.
