# Step 2 - a network keyed on the place in the level

## What the trace of step 1 showed about the 32 code numbers
- The code is almost only a function of the **scroll position of the screen** (how far the level has scrolled).
  It moves on a smooth curve inside a ~6-dimensional subspace (5 principal components hold 98% of the variance); 4 px of
  scroll move the code by about 0.5, the scatter at a fixed scroll is 0.1-0.3. A nearest-neighbour lookup between games
  finds the scroll to ~2 px.
- Mario himself (height, rising / falling) and the Goombas are practically invisible in the code: at a fixed scroll the
  code changes by only ~0.03 per number between "Mario on the ground" and "Mario in the air", below the scatter.
  So the network cannot react to Mario or to enemies. It can only be a map **place -> buttons**.
- One more thing is visible: the blinking of the "?" blocks (period 12 decisions). While "?" blocks are on screen the
  code moves back and forth along one direction by up to 3.5. I tabulated that displacement D(s) too.
- The start screen (scroll 0-44) has the same code as the screen 768 px later (scroll 764-808, at pipe 4): the
  background repeats and the pipe does not show in the code. These two places must get the same buttons.
- Mario's x is scroll + 115 while he has never hit a wall; every wall hit adds about 5.

## What the trace showed about the game (measured, 12 px per decision when running)
- A jump is fixed by how many decisions A is held at its start: 1 -> 72 px long, 40 px high; 3 -> 108 px; full (7+) ->
  156 px long, 86 px high, 13 decisions. Pressing A again in the air does nothing.
- Goomba 1 is at x ~322 when Mario arrives; a jump that starts at x 282-300 is stopped by the bricks above (lands 60 px
  later) and passes over it. Goomba 2 walks right between pipes 2 and 3 and is at x ~689 when Mario arrives.
- Pipes can be cleared in one full running jump if the take-off is 51-129 px before the pipe (4-tile pipes).
- Deaths of step 1: Goomba 1 (7), Goomba 2 after standing at pipe 2 (11), pit 1 (6), pit 2 (2), later Goombas (4).

## Design
"N" zones: right+B (run). "A" zones: right+A+B. A jump starts at the first decision on the ground inside an A zone
that follows an N decision, and A stays held while Mario is inside the zone. So each A zone starts one planned jump, and
every N zone in front of it re-arms the jump. Take-off points (Mario x; scroll = x - 115, after pipe 3 x - 120):

| A zone starts at x | purpose | expected landing |
|---|---|---|
| start screen | (forced by the alias with pipe 4; harmless first jump) | |
| 285 | hop under the bricks over Goomba 1 | 345-357 |
| 377 | full jump over pipe 1 | 533-545 |
| 549 | full jump over pipe 2, lands just past Goomba 2 | 705-717 |
| 713 .. wall of pipe 3 | jump up the wall of pipe 3, then run off its right end (N) | ~815, ahead of Goombas 3/4 |
| 832 | full jump over pipe 4 | 988-1000 |
| 1075 | jump over pit 1, late take-off so that even a 1-decision jump clears it | 1231-1243 |
| 1273 | full jump over pit 2 | 1429-1441 |
| 1435 | jump over Goombas 7, 8 (above the brick at x 1504) | ~1600 |

All pipe walls lie inside A zones, so a Mario who stands at a wall keeps A held and jumps as soon as a random action
releases it. Beyond scroll 1384 nothing was recorded: there the dither of step 1 (A in ~80% of decisions) plays.

## Weights (filled in by `work/build.py` / `work/make2.py` from this design)
- Layer 1 (218 units): 7 fixed axes p_i = V_i.(code - mean) (principal axes of the recorded codes), each with a ladder of
  units ReLU(p_i - g), g every 0.5. From a ladder one can read p_i and a piecewise-linear p_i^2.
- Layer 2: 219 place cells b_k = ReLU(1.64 - |p - m_k|^2). m_k is the recorded mean code at a chosen scroll position
  (a table of recorded statistics, no fitting; where "?" blocks blink there are 2-4 cells per place along D(s)).
  Centres are 1.6 apart along the curve and sit symmetrically on both sides of every zone boundary. 16 more units make
  the dither.
- Output: Q[4] = 0; Q[3] = 20 * sum_k y_k b_k + dither, y_k = +1 in N zones and -1 in A zones; other actions -100.
- Check with forward() on the pictures of step 1: the network gives the zone's button in 97-100% of the recorded
  decisions (95% at the wall of pipe 3, where the code moves slowly).

## Expectation
- Most games should now pass Goomba 1 and the four pipes without standing still; I expect many to reach pit 1 and
  some to pass pit 2 (x > 1500). Random actions (5%) will break several jumps. Mean x: 1000-1300.
- Uncertain: the landing next to Goomba 2 (x ~705), Goombas 3/4 after pipe 3, and the Goombas near x 1250.
