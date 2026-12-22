# Step 4 — a reliable entry into the 4th pipe

## What the step-3 trace showed (score 2838, 25 flags)
* 18 of the 27 games that reached the 4th pipe entered it; all 18 found the exit and none died behind it any
  more (the jump from the exit pipe onto the block row works). The 9 others walked on along the normal route;
  2 of them died in a Goomba group at x 2020.
* Why 9 missed: braking (left) above the pipe made Mario land at x 906-912 and stop there. The entry needs
  x in [916, 924) with "down" held, and "down" is seen one frame late. Walking from a standstill he crossed
  the middle of the pipe at 5 px per decision, so the first "down" after the crossing came at x 924 - just too
  late; coming back from the right he was moving out of the window when "down" arrived; and after walking
  left his screen column dropped to 7, where the 3rd and the 4th pipe cannot be told apart, so the rule
  "walk left" switched off and he left the pipe.
  The entries that worked were the ones where he slid into the window with "down" already held.
* 3 games died before the 4th pipe (random actions at the 3-high pipe / at the 3rd pipe). Not changed here.

## Change (only the PIPE family and some trimming; 439 hidden units)
* In the air above the pipe's left tile (feet row 4 or 5): **down** instead of left. No acceleration, the
  drift of the jump is kept, and "down" is already held when he lands, so there is no late frame.
* On the left tile: "down" until he has stood there for 3 frames (unchanged); then, instead of walking,
  a **small hop** (right + A for one decision). During the hop the rule above holds "down", so he moves
  about 4-5 px per hop and lands with "down" held; the window is 8 px wide, so one of the landings is
  inside it. This replaces the walk whose step was too large.
* On the right tile: "down" if he came from the left tile (unchanged) or has just landed there
  (feet not in row 6 in one of the 3 older frames); otherwise "walk left" where the pipe is known to be the 4th.
* Above the right tile: brake where it is known to be the 4th pipe, else no button.
* Trimming, to free units: family A only at columns 4-11 for rows above the ground (0-11 on the ground),
  family B rows 5-10, ROOM rows 6-8. The pit-edge unit now adds 400 to Q[4] so that the inhibition unit
  (-12) can never cancel it.

A trial call (`score`, call 004) tested this together with a new "wait on the 3-high pipe until the Goomba
is away" logic: all 23 games that reached the 4th pipe entered it (8-27 decisions) and all 23 reached the
flag, but the waiting logic itself was wrong (7 deaths at x 670-700: Mario leaves the pipe at full speed and
lands 3 cells further than I had assumed, next to the Goomba). So the waiting rules are **not** in this step;
the 3-high pipe is handled exactly as in step 3.

## Checks
`work/test5.py work/try6.npz ref6 0 1 2 3 4`: 0 mismatches between the weights and the plain-Python rules
(`work/ref6.py`) on 50000 made-up maps and on all 33734 recorded maps of calls 000-004.

## What I expect
The same 3 early deaths as in step 3 (same games, same random actions up to there), and nearly every other
game through the pipe to the flag: about 27 flags, score about 2900.
