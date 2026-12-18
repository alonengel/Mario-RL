# Step 6 - "air return": a jump that starts on a pipe top above enemies comes back down on the pipe

## What step 5 showed (score 2687, 22 flags - best so far)
From the trace of call 004, the 8 games that did not finish:
- 7 needed a random action at a critical decision: a random jump on / at the edge of a pipe top with Goombas
  below (3 games: x 707, 793, 864), a random release on the first rise of the long jump over the four Goombas
  (1), two random actions in a row on the first two rises of the jump over the 3-wide pit (1), a random jump
  into the Koopa under a low block (1), a random jump one decision early under the `?` block of column 112 (1).
- 1 game without a random action: the 1-decision hop taken at x 1755 clipped the left side of that `?` block.
- Counting waiting decisions: in 9 of 30 games Mario flies over pipe 2, stomps the Goomba, lands too close to
  pipe 3 for a running jump, climbs it and waits 25-45 decisions on its top until the pair below has walked
  away. A random action is a jump with probability 5/12 * 5 % = 2 % per decision, so about half of these games
  get a random jump during the wait; the policy then pressed right (and often A) and he came down among the
  Goombas. Same pattern in steps 3 and 4.

## Change (written by `work/build7.py`, checked by `work/check7.py`)
New detectors in conv1: FEET (Mario's lowest cell, newest map) and STOOD0 (Mario in this cell 3 decisions ago
with solid below, and in the same row within one column 2 decisions ago - so he really stood there; a fast
flight over a pipe is in a cell for one map only). Both go through conv3 at full resolution.
New Linear-6 units, for the top row of a 4-high pipe (row 7) and of a 3-high pipe (row 8), per column c:
Mario's feet are above standing height in column c AND STOOD0 on the pipe top in column c-1, c or c+1 AND
the pipe is under him (solid in the top row and the row below) AND an enemy is on the ground row 1-7 columns
ahead. Then:
- another pipe column to his right: no button (Q[0] = 500);
- he is above the last pipe column, or just past it: left (Q[6] = 500).
Since 500 beats every jump unit, A is released, the jump stays a minimal hop, and he does not drift off the
pipe. The rule can only act in the first two decisions after he leaves the top upwards - which the policy
itself never does there (no take-off rule fires on a pipe top), so it only answers random jumps.
To make room: take-off units for rows 2-10 and hold units for rows 1-9 only (as in step 4).

Check on recorded maps (`work/replay.py`, calls 001-004, 32107 decisions): the new network decides
differently from step 5's in 56 decisions, every one of them within 3 decisions after a random jump from a
pipe top. An earlier draft also fired during the normal fast flight over pipe 3; the replay showed it and the
"same row 2 decisions ago" condition removed it.

## Expectation
Same play as step 5 except after random jumps on pipes 2 and 3. Of the three games lost that way in step 5
I expect two to continue; some games that survived a random jump there by luck may now go differently.
About 23-25 flags, mean x about 2800-2950.
