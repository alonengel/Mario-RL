# Step 2 - short hops, A held only for a reason; wait on ledges; press at once when landing by an enemy

## What step 1 showed (score 1308, 1 flag)
From the trace of call 000 (`work/look.py`):
- 14 games died at x about 690, 8 more at x 1520-1790: every time Mario came down from a full-height running
  jump (12 px per decision, about 12 decisions in the air = 9 cells) right in front of a Goomba/Koopa that was
  off-screen at take-off. The landing decision cannot jump (row changed), the next one is too late.
- 5 games died at x about 2470: full jump from a lower step of the second staircase, slow drift into the pit.
- 1 game: a random action replaced the single pit-edge decision.
- The "blocked, step left" rule never fired; nobody got stuck.

## Changes (all weights again 0, +-1, K=8, 10, 500; written by `work/build3.py`, checked by `work/check3.py`)
1. **Hop by default.** In the air (rising, or same row with nothing solid below / below-left) A is now held only if
   one of these is true, evaluated per Mario cell (r, c):
   - wall: solid at (r, c+1), (r, c+2), (r+1, c+1) or (r+1, c+2) - he is beside a pipe/step or not yet clearly
     above its top (his cell is 8 px ahead of his feet, so one row above the top is not yet clear);
   - pit: row 11 empty in column c, c+1 or c+2;
   - enemy below him 5-7 columns ahead: that is where a released hop comes down (about 20 more frames, 59 px,
     enemy walks 12 px towards him), so he keeps rising and flies over it.
   Otherwise A is released: a 1-decision hop (about 36 px high, about 70 px long) passes a Goomba or a pair, and the
   landing spot was visible at take-off.
2. **Pits.** Jump when the pit is in the next column (as before), and also one cell earlier when the pit is at
   most 2 wide (row 11 solid again at c+4): two chances instead of one. From a stair top this also starts the
   jump from the first top column.
3. **Landing next to an enemy.** New FALL detector (feet here, previous map not in this row or the row below).
   On the ground row, FALL + solid below + enemy 1-2 cells ahead presses A at once: if he has already touched
   down this is a real jump one decision earlier; if not he would have died anyway.
4. **Wait on a high ledge.** New EDGE detector (stands, cell below-right empty). On the last column of a ledge
   at least 2 cells above the ground (rows 0-8), with an enemy on the ground row 2-5 columns ahead - where he
   would drop - the action is left (Q[6] = 500): he steps back and hovers on the pipe top until the Goomba is
   next to the pipe or far away.
5. Unchanged: take-off rules for walls (1-2 ahead) and enemies (1-3 ahead), blocked -> left.

## Wiring
conv1 9 filters (SAME, RISE, AIR, FALL, BLK, EDGE + copies of solid/enemy/empty of the newest map); conv3: BLK
pooled, the rest at full resolution through 4 parity channels each; Linear 6: 359 units = 1 BLK, per column
pit1/pit2/holdpit/waitL, per cell J (take-off, 154) and H (hold, 130), 14 landing units; Linear 8: Q[3] = 1,
Q[4] = 10 * (jump units), Q[6] = 500 * (BLK + waitL).
Replaying the maps of call 000 through the new network (`work/replay.py`) gives the intended differences only:
release in mid-air without a reason, earlier pit press, landing press, "left" on pipe tops above a Goomba.

## Expectation
Far fewer deaths at x 690 and x 1500-1800, and the staircase pit should be passed (release above the stairs,
land on the top, jump from the top). I expect mean x around 1900-2300 and several flags. New risks: hops that
bump the row-7 bricks, slow hops that come down in front of the second Goomba of a pair, time lost waiting.
