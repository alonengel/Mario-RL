# Step 1 - a rule-based runner written directly into the weights

No training or search: every weight is 0, +-1, K=8, 10 or 100 and follows from the rules below
(`work/build.py` writes them, `work/check.py` runs `forward()` on hand-drawn maps to confirm the wiring).

## Policy I want
- Default: action 3 (right + B), always run right.
- Action 4 (right + A + B) when any of:
  1. RISE: Mario's feet are one row higher than one decision ago (keep A held while rising -> full jump).
  2. AIR: same row as one decision ago, nothing solid below or below-left (near the top of a jump; the
     below-left test stops a useless A press when he merely walks off a ledge).
  3. JUMP(r,c): Mario stands at (r,c) (same row as before AND solid below, so A was released on the landing
     decision and the press is a fresh one) and there is a reason: solid in his row 1-2 cells ahead (pipe, stair),
     enemy in his row 1-3 cells ahead, or no ground (row 11 empty) in the next column (pit, also from a stair top).
  4. LATE(c): Mario (same row) is in a column that has no ground in row 11: last-moment jump at a pit edge.
- Action 6 (left) when BLK: Mario in the same cell with solid to his right in all 4 maps. That only happens
  when he is stuck against a wall with A held uselessly; stepping left changes the map, A is released, and
  the next press is a real jump.

## How it is wired
- conv1 (7 of 32 filters): SAME, RISE, AIR, BLK as 3x3 detectors centred on Mario's lowest cell (bias makes
  them ANDs; Mario-below term makes them fire on the feet cell only, so big Mario works), plus plain copies of
  the newest map's solid / enemy / empty classes.
- conv3: RISE, AIR, BLK summed over 2x2 blocks (weights 1 on kernel [1:3,1:3], every cell counted once);
  SAME, solid, enemy, empty each kept at full resolution with 4 channels, one per (row, col) parity.
- Linear 6: 3 units = global sums of RISE, AIR, BLK; 16 LATE units (one per column); 165 JUMP units, one per
  Mario cell (rows 0-10, cols 0-14): ReLU(8*(SAME(r,c) + solid(r+1,c) - 2) + reasons), which is 0 unless Mario
  really stands there.
- Linear 8: Q[3] = 1 (bias); Q[4] = 10 * (all jump units); Q[6] = 100 * BLK. Others 0.

## What I expect
Mario should pass the first Goomba and the four pipes in most games and jump the two pits. I expect deaths
from Goombas met right after a landing (no way to jump on the landing decision), from jumps cut short by the
row-7 bricks, and possibly at the second staircase (x about 2450), where a full jump can overshoot the top
step into the pit. Guess: mean x between 900 and 1800; a few games may reach the flag (3160).
The trace of this call will show where games end, which decides step 2.
