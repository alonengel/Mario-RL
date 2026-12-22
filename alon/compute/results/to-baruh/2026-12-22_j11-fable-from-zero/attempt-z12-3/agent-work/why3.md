# Step 3 — take the 4th pipe (bonus room), do not land in pits, low ceilings

## What the step-2 trace showed (score 2258, 13 flags)
Of the 17 lost games:
* 4 fell into a pit after a **random jump** a few cells before it (the hop of a random A lands in the pit or
  on its edge with no decision left); 1 more fell at the last stair.
* 7 died at a **pair of Goombas under a row of blocks** (x 1520, 1790, 2760): Mario's head hits the block,
  the hop is cut to 5 decisions and he comes down between or in front of the two. With the enemy 4 cells
  away (the early trigger) this is nearly always fatal; from 3 cells he often lands on the first one.
* 3 at the 3-high pipe when a random action cut the long jump over it, 1 stuck against the 4-high pipe.
* 1 game got a random "down" exactly on the 4th pipe (x 918), entered the **bonus room**, and then stood on
  top of the exit pipe for 1850 decisions. The room bypasses all three pits and most enemies: its exit is
  the pipe at x 2616, 550 px before the flag.

A trial call (`score`, call 002, not a step) of a first version of the rules below gave 2615 with 15 flags:
14 of 27 games entered the pipe and all 14 found the exit. From its trace: the entry works only while
x is in [916, 924) (both feet on the two pipe tiles) and "down" is seen one frame late; 13 games missed
that window because they landed on the right tile or crossed the middle too fast; after the exit 6 of 14
died at the Goomba pair under the 4-block row (x 2741), always in the same way. This step fixes those.

## Rules added or changed (all hand-written, 494 of 512 hidden units)
1. **Family A (take-off)**: evidence is now weighted (enemy in the row within 3 cells, pit ahead: 64; wall
   within 3 cells: 4; enemy 4 cells ahead: 1; block 3 rows up at c+1 or c+2: -1 each). So the early take-off
   for an enemy 4 cells away is dropped under a low ceiling (back to the step-1 exception, which I had
   removed wrongly); the "enemy on lower ground" trigger moved to family LE.
2. **LE (ledge)**: feet on solid, no solid at (r+1, c+1), and either an enemy on lower ground within 6
   cells, or a solid at (r-1, c+3) / (r-1, c+4): a platform one row up. The second case is the exit pipe:
   Mario jumps from it onto the 4-block row and runs over the Goomba pair instead of meeting it under the
   blocks. Family R's "obstacle at feet level" window is widened to c+4 for this jump.
3. **RP (pit in the landing zone)**: rising, no ground at (11, c+2..c+5), and no solid in rows r+1..10 of
   columns c+1, c+2 (nothing to land on first, which excludes the stairs): keep A. A random or enemy hop
   that would come down in a pit is stretched over it.
4. **PIPE (feet row 6 on a 4-high, 2-wide pipe; patterns exclude stairs and brick rows)**:
   * in the air one row above the pipe: left (brake), so that he lands on the left tile slowly;
   * on the left tile: down, until he has stood there for 3 frames (he slides into the entry window with
     "down" already held); then walk right; when he crosses to the right tile: down;
   * on the right tile: walk left - only where the 3-high pipe that stands 8 columns left of the 3rd pipe
     would be visible and is not (so this is the 4th pipe); on the 3rd pipe nothing persistent happens.
   conv `1` got 3 channels (frames 0, 1, 2: Mario stands on a tile whose left neighbour is empty).
5. **INH**: on the ground with the left column of a 4-high pipe 2 or 3 cells ahead and no 3-high pipe 7
   columns behind it (= 4th pipe): Q[4] -12, which cancels the wall evidence only. Mario runs into the pipe
   and jumps from a standstill; that jump lands on the pipe's left part at walking speed (measured in the
   traces: x 912-926), instead of flying over the pipe.
6. **ROOM** (solid at (1, 0) = the left wall of the room, never solid in the level): feet in rows 5-8,
   columns 12-14 (on or above the exit pipe): left, so he drops into the gap and walks into the pipe mouth;
   no take-off at (10, 11).

## Checks
`work/test3.py work/try4.npz ref4 0 1 2`: the weights give exactly the action of the plain-Python rules
(`work/ref4.py`) on 35000 made-up maps (general scenes, pipe tops, the room) and on all 21173 recorded
maps of calls 000-002. On recorded maps the persistent "walk left" appears only on the 4th pipe, the brake
and "down" appear at the recorded arrivals on that pipe, and the jump from the exit pipe is triggered at
x 2627 (`work/where.py`, `work/replay_ref.py`).

## What I expect
More games through the pipe (about 25 of 27 instead of 14) and fewer deaths behind the exit. The games
lost before the 4th pipe (3 in the trial, random actions at the 3-high pipe) are not addressed.
Guess: 2750-2900, about 20 flags.
