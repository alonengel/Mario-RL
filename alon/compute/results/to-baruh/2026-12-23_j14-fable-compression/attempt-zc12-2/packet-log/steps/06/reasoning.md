# Step 6 - the pit in the third stairs, and smaller repairs

## What the trace of step 5 showed (score 2095.2, 9 flags)
Games lost per hazard: Goomba 1: 2, wall of pipe 3: 1, between pipes 3/4: 3, pit 2: 2, Goombas 7/8: 1, Koopa: 1,
Goombas 9/10: 4, **pit of stairs 3: 7**; nobody was lost at pit 1 or after the pit of stairs 3 (9 flags).
- The errors of step 4 are gone: no hop at x 216-222 at the start (the 2 losses at Goomba 1 are random actions at
  the take-off), no hop at x 1012 before pit 1.
- Pit 2, Goombas 7/8, Koopa: I suspected holes in the hold cells, but recomputing the network on the recorded codes
  shows A at every decision of those holds: the jumps were cut by random actions (the jump over pit 2 needs A for
  6 decisions; a later take-off is impossible because of the brick and the Goombas behind the pit).
- **Pit of stairs 3 (7)**: all 7 were Marios on foot (they fell into the gap between stairs 1 and 2, or hit walls),
  whose x minus scroll had grown to 134-149. Two ways to die: (a) the A zone on top of stairs 3 (scroll 2302)
  began only at x 2443-2454 for them, past the edge (recorded over steps 4+5: every press at x <= 2441 cleared the
  pit, every press at x >= 2443 fell in); (b) at the last wall of stairs 3 the hold zone made a full standing jump,
  which comes down exactly at the edge of the pit.
- Goombas 9/10 (4): 3 were Marios with x minus scroll 133-143 (line too late), 1 was a miss of the bright-state
  cells (one decision inside the 15 px zone, not recognised).
- Stairs 1/2: the single jump lands on top of the second stairs only for take-offs at x 2116-2124
  (2125 and later are stopped by the first step, 2114 and earlier hit the wall of the second stairs).

## Changes
1. Stairs 3: A on top from scroll 2290 (12 px earlier). The hold zone of the jump onto stairs 3 ends at scroll 2250;
   from 2250 to 2290 run cells: at the last walls of stairs 3 a Mario on foot now only makes the small hops of
   random A presses (safe) instead of a full standing jump.
   The jump onto stairs 3 starts 10 px earlier (x 2270), so that a Mario who flies lands earlier on top.
2. Goombas 9/10: dark-state cells from scroll 1632 (x 1752, the first take-off under the third "?" block),
   denser cells in the whole zone.
3. Koopa hop 5 px earlier (x 1620): Marios with a larger x minus scroll no longer hit the side of the "?" block.
4. Stairs 1/2: take-off line at x 2114.
5. Release band of pipe 3: weight 100 (the look-alike cells of the foot of stairs 2 press A there).
6. Tables rebuilt from calls 0-4.

## Check on recorded pictures (calls 0-4)
On top of stairs 3, scroll 2290-2302: A in 92% (was run); scroll 2250-2290: run in 99.7%.
Hop zone: 55% for scroll 1632-1648 (dark states only), 91% for 1655-1662. Start x 211-223: A in 0%.

## Expectation
Most of the 7 Marios lost in the pit of stairs 3 should now pass (all of them pressed A one decision too late).
Mean x 2300-2500, 13-16 flags. What remains is mostly random actions during the 12 jumps.
