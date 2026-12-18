# Step 8 - three rules for what happens after a random action: stay above the pipe, fly over a narrow pit, release a late stair flight

(These weights were scored as a trial in call 009: 2975.17, 27 flags. An intermediate version without rule 3
was trial call 008: 2952.3, 26 flags. The step logs the call-009 weights.)

## What step 7 showed (score 2907, 26 flags)
The 4 lost games all had random actions at critical decisions:
- x 797: waiting on pipe 3, a random jump (right + A). The air-return rule of step 6 answers for two
  decisions only (that is how far the 4 maps remember that he stood there); after that the policy pressed
  right again and he drifted off the pipe.
- x 1127: a random jump 5 cells before the 2-wide pit; the hop was released (the "pit in the landing zone"
  rule looks 2-4 columns ahead) and came down in the last cell before the pit, where the landing press was
  itself replaced by a random action.
- x 1416: two random actions in a row on the first two rises of the jump over the 3-wide pit.
- x 1679: a random jump into the Koopa under a low brick.
Measured on all traces: a decision without left/right in the air at full speed does not slow Mario (steps of
12, 12, 12, 12 px in 116 of 142 cases), a decision with left costs 1-2 px.

## Changes (written by `work/build9.py`, checked by `work/check9.py`)
1. **Stay above the pipe.** Mario 3 or more rows above the top row of a 4-high pipe (rows 0-4, above a column
   that is solid in rows 7 and 8), NOT rising, enemy on the ground row 1-7 columns ahead: no button if another
   pipe column is to his right, left if he is above the last one. Needs no memory. The normal flights over
   pipes 3 and 4 pass 2 rows above the top (row 5), so they are not touched.
2. **Narrow pit 5 columns ahead.** Rising, row 11 empty at c+5 and solid again at c+7 (pit at most 2 wide),
   no block on the ground in the next 3 columns: keep A. From there the full jump clears a 2-wide pit with
   8-24 px to spare (not a 3-wide one, hence the c+7 condition), instead of landing in its last cell.
3. **Late stair flight** (found in trial call 008, where a game that had finished before was lost at the
   staircase pit: a random action replaced the take-off decision in front of the second staircase, the jump
   started one decision later and came down just behind the stair top). In all 24 normal flights of that call
   the pit is 4 columns ahead when he rises through row 6; in the late one it is 3 ahead. New unit: RISE at
   row 6 AND two decisions ago at row 8 (a long flight - a jump from the step below the top has him at row 7
   then, and that jump must keep A) AND row 11 empty at c+3 AND a block on the ground at c+1. It adds 1000
   to Q[3], so A is released one decision earlier and he lands on the stair top.
4. Air rules only for Mario's columns 5-10 (was 2-11) to stay inside the 512 hidden units (506 used).

Replays: against step 7's network the call-008 version differs, on 36107 recorded decisions, only after
random jumps on pipe tops or before pit 1. Rule 3 changes exactly 1 of 52590 recorded decisions: the late
flight.

## Result
Trial 009: 27 flags. The pit-1 game flies over the pit; the late stair flight lands on the top and jumps the
pit. The pipe-3 game is still lost: he now comes back down on the pipe, but on its last column and still
moving right, and slides off. Lost games left: that one, the double random action at the 3-wide pit, and the
random jump into the Koopa.
