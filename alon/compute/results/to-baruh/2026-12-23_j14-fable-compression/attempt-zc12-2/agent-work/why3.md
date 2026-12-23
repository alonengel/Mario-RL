# Step 3 - longer route (to the first stairs), safer pipes 3/4, cheaper cells

## What the trace of step 2 showed (score 1319.9)
The place-keyed design works: the jumps start where the zone table says (take-offs at x 287-299, 378-394, 548-560).
Where the games ended:
- 2 at Goomba 1 (random actions), 1 at x 713.
- **8 between pipes 3 and 4.** Reason: the jump over pipe 2 comes down on Goomba 2 (it is at x ~701 then), Mario
  bounces and reaches the wall of pipe 3 **in the air**, where the A zone has already begun. A pressed in the air does
  not start a jump, so he stood at the wall holding A until a random action released it (34 decisions on average).
  After that the two Goombas behind pipe 3 were anywhere, and running off the pipe landed on them in 7 games.
  The 6 games that reached the wall on the ground (no stomp) all passed pipes 3 and 4.
- 5 in pit 1: 3 after a random 1-decision jump shortly before the take-off line (Mario then crosses the line in the
  air and never jumps), 2 because the line was too close to the edge (Mario's x minus scroll was up to 140, not 120).
- 1 pit 2, 1 at Goombas 7/8 (random actions cut the jump).
- Beyond the recorded places (dither): 2 at the Koopa (x 1677), 5 at Goombas 9/10 (x ~1790; several jumped into the
  side of a "?" block at x 1732 and fell in front of them), 2 further on, and 3 stood for ever between the two
  staircases at x 2226 (static picture, constant button).

New facts about the code:
- With a scroll estimate exact to ~1 px (phase of the ground bricks) Mario's x is scroll + 115 until the first wall hit.
- Places 768 px (and 1536 px) apart can have the same code, e.g. scroll 880-890 (x ~1000) looks like scroll
  1641-1665 (x ~1760), and scroll 100-112 too. A zones must therefore be chosen so that their look-alikes may also
  press A, or the look-alike gets precise "run" cells.
- Around the wall of pipe 3 the code moves only 1 unit in 30 px, too little for zones.

## Changes
1. **Cells.** A zones are now "detected" by precise cells (weight -20); run zones are covered by a few broad cells
   (weight 0.05) that only have to beat the dither (0.08). Precise run cells (weight +20) are used only where a
   boundary must be exact or a look-alike place must be protected. 215 cells instead of ~440 for the old layout.
2. **Goomba 2 / pipe 3 / pipe 4.** The jump over pipe 2 now starts at x 543-555, so that it always comes down on
   Goomba 2 (kills it). Mario then waits at the wall of pipe 3 (safe: nothing can reach him), jumps up when A is
   released, and on top of the pipe A is released once and pressed again at the last decision on the pipe
   (x ~757): a full jump from pipe 3 to the top of pipe 4, over the two Goombas. Because zones do not work there, this
   is done with one A cell for the whole place and a "band" detector: u = position of the code on the line from the
   recorded code "standing at the wall" (u = 0) to the recorded code "last decision on the pipe" (u = 0.92); A is
   released for 0.235 < u < 0.695. On the recorded pictures: A in 92-98% of the decisions at the wall, released in
   67% at x 745-752, A in 96% at x 755-763.
   On pipe 4 A is pressed while still in the air (no jump); Mario runs off its right end.
3. **Pit 1**: take-off line 10 px earlier (x ~1064) - also a 1-decision jump from there clears the pit.
   The place x ~1000 (look-alike of x 1760) gets precise run cells.
4. **New zones behind x 1600** (take-off x; scroll = x - 119):
   - 1624: 1-2-decision hop that comes down on the Koopa (it stands at x ~1700 under the first "?" block).
   - 1760: hop under the third "?" block (the block stops it) over Goomba 9, down on Goomba 10.
     Its look-alike at the start (x 215) presses A too: a harmless hop under the first "?" block of the level.
   - 1914: full jump over Goombas 11, 12 that lands behind Goomba 14 (x 2070-2082).
   - 2070: full jump onto the top step of the first stairs (lands x 2185-2197), A released in the air.
   - 2190: jump from the top step over the gap to the second stairs. The same A zone covers the wall of the second
     stairs (where 3 games stood for ever): a Mario who falls into the gap jumps up as soon as A is released.
   Beyond scroll 2104 nothing is recorded: dither.

## Expectation
- Fewer deaths between pipes 3 and 4 (the jump from pipe 3 should work in about 2 of 3 games; the others run on the
  ground as before), fewer in pit 1, and most games that reach x 1600 should now reach the stairs (x 2150-2300).
- Mean x 1500-1800. A few games may pass the second stairs; none will finish (unknown places from x 2230).
