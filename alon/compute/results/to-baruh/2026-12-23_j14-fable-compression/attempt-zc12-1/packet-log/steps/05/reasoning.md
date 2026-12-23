# Step 5 — make the long jump over the two Goomba pairs hold, get out of the valley, jump the pit of the second stairs

Step 4 scored 1559 (step 3: 1525), best game 2472. From its trace:
- Koopa: no death any more (step 3: 2).
- Goomba pair met at x~1785: as predicted it is decided by the blink phase of the ?-blocks. All 8 games that pressed A
  at x 1757-1785 passed, the 8 that got no press (light phase: code = "no A" places elsewhere) died. Unchanged here;
  I found no way to press there in the light phase that does not also press at s 859-894 (landing after pipe 4)
  or at the start of the level.
- The next two pairs (x 1945-2059): the full jump J11 was pressed at x 1913-1929 as designed, but 1-2 decisions later
  the network chose "no A" once (qR 13.3 vs qJ 12.5) and the jump stayed a hop that came down between the pairs:
  7 deaths at 1959-2027. Cause: the place s 1800-1812 looks like s 278-290 (Mario leaving the first brick row,
  "no A", distance ~1.5); my J11 cells there had been shrunk (radius 0.6-0.9) to protect that early place and the
  early cells, with radius 3.2, outvoted them.
- First stairs: one game pressed at x=2117 and landed on top of the far stairs, as designed; one pressed at 2127,
  ended on a step, later in the valley (x=2226) until the time limit, because the valley's code looks like the
  corridor between pipes 2 and 3 ("no A"). Two games reached the second stairs, got on top by jumps from standing
  and walked into its pit (x 2448-2480) with A held all the way.
- The blinking ?-blocks have a period of exactly 12 decisions (6 light, 2 medium, 2 dark, 2 medium).

Changes (rows up to s=1390 untouched):
1. Rule for a later cell that had to shrink because it resembles a proven early place with the other action: it now
   votes 2.5x. It only fires close to its own place (the early place stays out of its radius), so there it should
   win. On the recorded decisions the J11 zone 1781-1885 goes from 0.88 to 1.00, the early zones are unchanged.
2. Valley behind the first stairs: 5 hand-placed cells on the codes recorded while standing there (two games, camera
   2084 and 2104, plus 3 points between), radius 0.6, vote 3x, action A. No recorded decision of the proven part
   comes closer than 0.71 to them. Replayed on the two recorded stays: A in 85-96% of the first 150 decisions,
   runs of 55 and 111 in a row (a jump from standing needs about 8).
3. Second stairs (steps at x 2368-2416, pit 2448-2480), new rows:
   s 2212-2278 A (Mario standing against a step jumps), s 2278-2292 one cell "no A" with vote 3x, s 2292-2334 A.
   Replayed on the two recorded games on top of the stairs: A is released at x~2413-2429 and pressed again at
   x 2438-2440, i.e. a fresh jump from the top, 6-8 px before the edge. The camera lag was 134-140 there; for a much
   smaller lag the "no A" cell would sit on the standing position at the last step, and Mario would need a random
   A press to get up.
198 place cells (s 0 to 2334) + 5 valley cells + 2 stripes. forward() check as before (codes 1e-6, actions equal).

Expected: the 7 deaths at the second and third Goomba pairs should mostly turn into games reaching the first
stairs (x 2130-2230) or further; a few may cross the second pit and enter unknown level beyond x=2550. The Goomba
pair at 1785 still costs about half of the games that get there. Mean maybe 1650-1750.
