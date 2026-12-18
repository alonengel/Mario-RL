# Step 4 - no first-rise hold under a low block; enemy hold ignores enemies behind a pipe and starts one cell closer

## What step 3 showed (score 2544, 17 flags; nobody died at the staircase pit any more)
From the trace of call 002:
- 6 games died at x about 1790. The take-off for the Goomba pair is 1-2 cells before the `?` block of column
  112 (row 7). The new "first rise always holds" makes the hop 2 decisions long (about 47 px high): Mario hits
  the block (from below, or its left side) and drops in front of / onto the side of the pair. In step 2, with
  the 1-decision hop (rows 10, 9, 8, 8, 9), all 22 games that came here passed.
- 3 games died at the four Goombas (x about 2020): in all three a random action replaced one of the 5-6 hold
  decisions of the long jump. The 17 games without such a random action flew over all four.
- 1 game (x 2762): a random jump with the pair 5 cells ahead; released on the second rise with the Goombas
  at +3/+4, he came down on them.
- 1 game (x 673): rising beside pipe 2, the enemy-hold kept A because of the Goomba behind the pipe; he flew
  over the pipe and landed in front of it (the release-above-the-pipe-top never happened).
- 1 game: a random action at the single take-off decision of the 3-wide pit. 1 game: a random jump while
  waiting on pipe 3.

## Changes (written by `work/build5.py`, checked by `work/check5.py`)
1. **Low block.** On the first rise (row 9) a floating block 2 rows above him in columns c..c+3 (solid in
   row 7, not solid in row 8) vetoes the hold: -K for the row-7 cell, +K for the row-8 cell under it, so a
   pipe or stair (solid in both rows) is not affected. Under a low block the hop is again 1 decision long.
2. **Enemy hold in its own units (HE, per column)** instead of inside the per-cell hold units:
   rising (rows 0-8) or same row (rows 0-7), an enemy on the ground row 4-7 columns ahead (was 5-7), and a
   veto (-K) if a block stands on the ground in the next 3 columns. So the Goomba behind a pipe no longer
   keeps A, and with the enemies at +3/+4 on the second rise he keeps rising one more decision and passes.
3. Every unit now has a gate weight G = 200 (was K = 8) so that the new +K terms can never switch a unit on
   without Mario being in its cell (my check maps caught exactly that mistake in the first draft); K = 16.
4. Take-off units only for rows 2-10, hold units for rows 1-9 (rows nobody stands / rises in).

Replaying call 002's maps through the new network changes: release on the first rise under blocks (146
decisions, x 200-400, 1600-1800, 2700), release beside pipes with the enemy behind the pipe (66), and a few
extra holds with the enemy at +4.

## Expectation
The x 1790 cluster should disappear (as in step 2), the 4-Goomba passage stays as in step 3. I expect about
21-24 flags and mean x about 2800-2950. What remains is mostly caused by random actions at critical moments.
