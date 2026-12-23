# Step 8 - where Mario starts to stand "further right on the screen", and the Koopa line

## What the trace of step 7 showed (score 2172.6, 12 flags, new best)
Lost per hazard: Goomba 1: 2, wall of pipe 3: 1, between pipes 3/4: 2, pit 1: 2, pit 2: 2, Koopa: 1, Goombas 9/10: 3,
Goombas 11-14: 2, pit of stairs 3: 1 (was 4), Goombas 15/16: 2.
- The changes of step 7 did what they were meant to do: all 15 Marios that reached stairs 1 jumped it cleanly into
  the gap, and 14 of 15 crossed the pit of stairs 3 (10 of 14 before).
- Almost all remaining losses that are not a random action in the middle of a long jump have one cause: Mario stands
  further right on the screen than the lines assume (x minus scroll 123-152 instead of 115-122), so every line
  comes late for him. I followed x minus scroll through each game to see where it grows:
  1. **At the first bricks (x 320), +8, in 6 of 28 games.** Three of them without any random action: their decisions
     fall on scroll 172, 184, 196, all three inside the A zone of the hop over Goomba 1 (170-196). With A held three
     times Mario rises beside the first brick instead of under it and is pushed back. Every Mario whose decisions
     fall elsewhere holds A twice and passes at +0 (22 games). Of these 6 Marios, 5 died before the flag in step 7
     (pit 1 at +133, between the pipes because the release band on pipe 3 came at the wrong place, Goombas 9/10 at
     +135, Goombas 15/16 at +152) - and the same 5 in the trial before.
  2. At the "?" block of x 1696, +8: the Koopa hop (2 decisions of A) comes down on the Koopa, which waits at x 1700
     under that block. A take-off after x 1613 is still above 11 rows at x 1682 and touches the side of the block;
     a take-off before x 1602 hits the bricks of x 1600-1632. In step 7 I had moved the line 4 px later: 4 of 20
     Marios touched the block (1 with the old line), two of them died later at lines that came late.
  3. At walls (pipe 4 on foot, stairs): unavoidable with this design.

## Changes
1. The A zone of the hop over Goomba 1 ends at scroll 192 instead of 196: nobody holds A a third time. Some Marios
   (first press at scroll 180-182, x 295-297) now hold A once instead of twice; the bricks end that hop anyway, and
   the one recorded hop with A held once (x 293) passed.
2. Koopa line 2 px earlier than step 7 (zone 1488-1510, first press x 1603-1615 for Marios at +119).
Everything else is network 13 unchanged (same tables).

## Check on recorded pictures (forward() on the decisions of calls 0-11)
Networks 13 and 14 differ in 205 of 108450 recorded decisions, all in the two places: scroll 190-196 A -> run
(194-196: 46% -> 0%), scroll 186-190 A 100% -> 90-95%, scroll 1482-1488 run -> A, 1510-1514 A -> run.

## Expectation
The 3 Marios that were pushed back at the first bricks now play like the other 22: about half of them should reach
the flag instead of none or one. Fewer Marios touch the "?" block. About 2250-2300, 14 flags; the two Marios that die
at Goomba 1 and the long jumps cut by random actions (pit 1, pit 2, Goombas 11-14) remain.
