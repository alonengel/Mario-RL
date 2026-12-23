# Step 5 - remove the losses that step 4 showed were my own design errors

## What the trace of step 4 showed (score 1854.3, 10 flags)
Games lost per hazard (30 games): Goomba 1: 5, wall of pipe 3: 1, between pipes 3/4: 2, pit 1: 4, pit 2: 3,
Goombas 9/10: 2, pit of stairs 3: 1, Goombas 15/16: 2; all 10 games that passed Goombas 15/16 reached the flag.
Causes, read from the trajectories:
- **Goomba 1 (5)**: the look-alike of the hop at x 1772 pressed A at the start already at x 216-222 (its cells were
  made bigger in step 4). A hop from there with A held 2 decisions hits the side of the first "?" block
  (recorded: take-offs at 216-222 died, 224-233 were clean head bumps).
- **Pit 1 (4)**: the same bigger cells also fired at their second look-alike, x 1012-1016: a 1-decision hop that
  lands at x 1085, behind the take-off line of the pit jump (x 1064), so A is pressed in the air and no jump starts.
- **Pit 2**: 1 of 3 was a hole in the coarse hold cells (A dropped after 3 decisions), 2 were random actions.
- **Goombas 9/10 (2)**: Marios who had jumped up the wall of pipe 4 (x minus scroll 132-143): the line came too late.
- **Goombas 15/16 (2)**: the hop was not triggered (cells did not cover the blink state; the place had been
  recorded once).
- **Wall of pipe 3 (1 + 1 stuck for 800 decisions)**: Marios who arrived with scroll 596-604 at the wall got
  A and run alternately (1-decision hops).
- Stairs 1/2: the single jump works only for take-offs at x 2118-2125 (recorded: 2107-2114 hit the wall of the
  second stairs just below its top, 2124 landed on top). Those who fell into the gap got out after a wait.
- The jump from pipe 3 to pipe 4 works in ~70% (the release band has to tell positions 8 px apart where the code
  moves 0.04 per px); the others jump up the wall of pipe 4 as before.

## Changes
1. The hop over Goombas 9/10: normal-size cells, counting double. The cells for scroll 1640-1655 exist only for the
   dark blink states (in those states the place has no look-alike), the cells for the bright state start at scroll
   1655 (x 1775). So Mario takes off at x 1760-1787 depending on the blink, and Marios with a larger x minus scroll
   still get an early enough line in half of the cases.
2. Precise run cells (double weight) at the start for x 207-224, as already at x 992-1024: the look-alike of the
   hop can press A at the start only from x 224 on (clean head bump under the "?" block).
3. Denser coarse cells inside hold zones (no hole over pit 2).
4. Stairs 1/2: take-off line 7 px later (x 2118).
5. Goombas 15/16: zone rebuilt from the 12 recorded passes (blink displacement now known there).
6. Wall of pipe 3: one more A cell at the recorded code of "standing at the wall with scroll 594-607".
7. All tables (mean code and blink displacement per scroll position) now use calls 0-3.

## Check on recorded pictures (calls 0-3, forward())
- start x 211-223: A in 0% of the recorded decisions (was the cause of 5 deaths); x 223-235: 30-50% (bright state).
- x 992-1024: A in 0%. Hop zone scroll 1640-1648: 50% (dark states only, as designed), 1655-1662: 91%.
- no "run" decision inside any hold zone except the designed ones; wall of pipe 3: A in 90-98%.

## Expectation
Goomba 1 back to 1-2 losses, pit 1 to 1-2, a few more at the end. Mean x 2100-2400, 12-16 flags.
The 5% random actions remain: each of the ~12 jumps of the route can be broken by one.
