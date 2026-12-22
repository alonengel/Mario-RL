# Step 1 - a reactive controller written by hand

No weight was fitted or searched. `work/build.py` places every weight by rule; `work/check.py` runs `forward()`
on hand-made maps to confirm that the logic is the intended one (all checks pass).

## Policy
Only 4 actions can win: 1 = right, 2 = right + A, 3 = right + B, 4 = right + A + B. All other outputs have bias -10.
Mario walks right (no B: a walking jump is about 5 cells long, which the 16-column map can foresee; a running
jump is not). A is pressed in exactly two cases:

1. **Start a jump**: Mario stands (solid directly below his feet), the press is fresh (see below) and there is a
   trigger: the cell right of him is solid or an enemy, an enemy is 2 cells right in his row, or the cell
   below-right is not solid (pit / end of a pipe, stair or block).
2. **Keep the jump going**: Mario is in the air and one of the 3 older maps shows him one row lower (he is still
   rising). A stays held to the top of the jump (needed for the 4-cell pipes), then is released during the fall,
   so the next press on the ground is a new one.

Fresh press: the game only jumps when A goes from released to pressed on the ground. With s1, s2, s3 = "Mario was
in this row 1, 2, 3 decisions ago", A may start a jump iff s1 and (not s2 or s3). That gives: no press on the
decision of landing (he may still be a few pixels in the air), a press one decision later, one forced release if
that press did nothing (A stuck from the air, e.g. after a random action), then presses again.

Pits (bottom row of the map empty), using Mario's column:
* rising and a pit starts 4-5 columns ahead (3 if it is 3 wide): release A -> short hop that lands before the pit
  instead of a full jump that would come down in it (random A presses, enemy jumps near a pit);
* rising and a pit under or within 2 columns: hold A whatever else;
* pit 1 or 2 columns ahead: add B (actions 3 / 4) so the pit jump is a running jump, long enough even if a random
  action cuts A short.

## Weights
* conv 1 (7 of 32 filters): detectors centred on Mario's feet in the newest map: FEET, OKG (stands + fresh press,
  uses Mario channels of all 4 maps), RISE, TNEAR, TLEDGE, TE2, and a copy of "solid".
* conv 3 (11 of 64): each output cell pools its own 2x2 block (kernel entries [1..2][1..2]); pairs with bias 0 / -1
  turn counts into 0/1; even/odd column versions keep Mario's exact column; bottom-row solid per column.
* Linear 6 (49 of 512 units): H_JUMP = OKG and trigger; per Mario column c: U1 = rising and not "pit where a full
  jump lands", U2 = rising and pit near, V = pit 1-2 columns ahead.
* Linear 8: Q[1] = 0.5; Q[2] = H_JUMP + sum(U1 + U2); Q[3] = 0.4 + 0.5 V; Q[4] = Q[2] - 0.1 + 0.5 V.

## Expectation
The all-zero network stays at the start (x about 40). I expect this one to pass the first Goomba and the four pipes
in most games and to reach the flag in some; mean x perhaps 1200-2000. Likely deaths: landing right in front of a
Goomba (no jump possible for 1-2 decisions), Goomba pairs under blocks (head bump shortens the jump), random
actions at a pit edge. The trace will also tell me whether my assumptions about the map (Mario row 10 on the
ground, enemies in the same row, jump lengths) are right.
