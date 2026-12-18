# Step 7 - climb the block when the hop would hit its side; no waiting on floating blocks

(This network was first scored as a trial, call 006: 2906.83, 26 flags. The step logs the same weights.)

## What step 6 showed (score 2732, 22 flags)
From the trace of call 005:
- 3 of the 8 lost games died at x about 1785-1790, at the `?` block of column 112 (row 7), where the Goomba
  pair arrives. All take-offs there in steps 5 and 6 (calls 004, 005): take-off x <= 1755 -> the 1-decision hop
  reaches the block's left side while Mario's head is at block height, his x stops, and he drops in front of
  the pair (9 take-offs, 6 died there); take-off x >= 1757 -> he is already under the block when the head gets
  there, bumps it from below, keeps moving and comes down ON the pair (40 take-offs, all passed).
- At take-off the two cases look the same on the map (the boundary lies inside one cell). One decision later
  they do not: in every stalled case the first-rise map has the block exactly 2 columns ahead, in every good
  case 1 or 0 columns ahead (the boundary, take-off x 1756, is 36 px before the block's face, i.e. exactly a
  cell boundary for his centre 12 px later).
- The same "hits the side and drops" happens at the first Goomba (brick of column 20) and at the Koopa (block
  of column 106) in most games - but there the enemy is 1-2 cells ahead at that moment and he drops ONTO it
  (stomp). At column 112 the pair is 3-5 cells ahead, so he drops in front of it.
- The other 5 lost games each needed one or two random actions at a critical decision (two pits, pipe top,
  Koopa, the four Goombas).

## Changes (written by `work/build8.py`, checked by `work/check8.py`)
1. **Climb.** New Linear-6 unit per column c: RISE at row 9 (first rise) AND solid at (7, c+2), and none of:
   solid at (7, c), (7, c+1) (then he passes under it), solid at (8, c+2) (a pipe, not a block), enemy on the
   ground row at c+1 or c+2 (then the drop lands on it, as at the first Goomba and the Koopa). It presses A,
   so the jump is not released. On the second rise (row 8) the block is diagonally above-ahead: new hold
   reason "solid at (7, c+1)". From row 7 on the existing wall-hold reasons keep A until he is two rows
   above the block; he gets on top, walks off its right side, and by then the enemies have passed under it.
2. **No waiting on floating blocks.** The two wait rules now also need solid in row 9 under Mario's column
   (a pipe). Otherwise he would step back off a 1-wide block with the pair below.

Replay of calls 002, 004, 005 through the new network: on the first rise it now holds in exactly the 5 games
of call 005 that stalled at the block of column 112 (and in none of the 20 that passed), plus 3 isolated jumps
elsewhere; the remaining differences are A presses on a second rise after the hop had already been released
(no effect) and 7 "left" decisions on top of blocks that become "right".

## Result expected
The trial call gave 26 flags: all 5 stalled games climbed the block, dropped behind the pair and finished.
The 4 games still lost each have random actions at critical decisions (two in a row at pit 1 and at pit 2, a
random jump on pipe 3, a random jump into the Koopa).
