# Step 3 - longer first hop, landing presses, no useless presses above a surface, fly over pits in the landing zone

## What step 2 showed (score 2094, 7 flags)
From the trace of call 001:
- 9 games died at x about 2020: the two Goomba pairs (4 cells apart). The 1-decision hop over the first pair is
  released when the second pair is still 7-8 cells ahead - off the map, because at full speed Mario sits in
  column 8-9 - and comes down right in front of it.
- 6 games died at x about 2470, in the pit behind the second staircase. The flight over the stairs ends on the
  LAST top column; the landing decision did not press, and 12 px later he is past the edge. In those games A had
  also been pressed uselessly in the air just above the top, so even a press on landing would not have counted.
- 3 games fell into pit 1 / pit 2 after a random jump: once landing in the last cell before the pit (no press
  on the landing decision), twice coming down inside the pit after a hop that was released too early.
- 5 games died between pipes 2 and 4 (Goombas trapped between pipes); the wait on the pipe top often came too
  late because he lands on the right half of the pipe top and "left" barely slows him in one decision.
- Measured on that trace: a fresh A press on the landing decision produced a jump 21 times out of 25.
- A standing jump next to a 4-high pipe gets on top every time (many examples), and "blocked -> left" freed a
  stuck Mario as designed.

## Changes (weights 0, +-1, K=8, 10, 500, written by `work/build4.py`, checked by `work/check4.py`)
1. **First rise holds.** RISE at row 9 with ground under him (first decision after a take-off from the ground)
   always keeps A, so a hop lasts at least 2 decisions (about 83 px). The decision to go on is taken one
   decision later, when an enemy 5-7 cells ahead (the landing zone) is inside the map.
2. **Pits.** Take-off units now need STAND (solid below) - no presses in mid-air. New LAND detector (feet here,
   solid below, previous map not in this row or the row below): on a landing decision with the pit in the next
   column A is pressed at once (ground or stair top). Early jump (pit 2 ahead, at most 2 wide) only from the
   ground row.
3. **Hold rules split into rising (HR) and same-row (HA).** Same reasons as before (wall, pit under/next, enemy
   in the landing zone), wall look-ahead 3 cells instead of 2; but HA is switched off when a surface is 2 rows
   below him (he is about to land and A must be up before that) - this removes the presses above the stair top.
4. **Pit in the landing zone (HP).** While rising, if a pit starts 2-4 columns ahead - where a released hop
   comes down - and no block stands on the ground in the next 3 columns (so not above the stairs), keep A and
   fly over it. With the numbers of the trace a full jump clears a 3-wide pit from there.
5. **Waiting.** Besides "left" on the last column of a high ledge, "no button" (Q[0] = 500) on the column before
   it when an enemy is in the drop zone, so he starts to stop earlier.
6. Removed: the press when his cell is already over the pit (it never produced a jump).

Replaying call 001's maps through the new network (`work/replay.py`) changes only: first-rise holds (159), a
few holds for wall +3 / pit zone, landing presses on the stair top (11), no-button on pipe tops (95), and
releases at same-row decisions near a surface (95).

## Expectation
The x 2020 and x 2470 clusters should shrink to a few games each, the random-jump pit deaths mostly disappear.
I expect mean x about 2500-2700 and 13-18 flags. Risks: the longer hop comes down nearer to a following
enemy in some layouts (the landing press is the backup), and the new holds change flights I have not seen.
