# Step 9 — hold A across the first brick row, earlier take-off at pit 1, later take-off at the Goomba pairs, one cell per valley stay

Step 8 scored 1938 (9 games at the flag). I tested three variants of this step as trial calls (009, 010, 011:
1971, 1967, 2058) and read their traces; this is the third one.

What the traces of step 8 and of the trials showed, and the change made for each:
1. Second and third Goomba pair (met at x 1945-2059, crossed by one full jump J11).
   a) Over calls 6-9, a ground Mario who pressed at x <= 1893 landed just in front of the fourth Goomba in 7 of 11
      cases, one who pressed at 1894-1915 in 2 of 20. -> J11 starts at s=1774 instead of 1766, which moves every
      early press to the next decision (replay: first press at x 1902-1919 for all recorded games). A Mario who came
      down on the single brick at x=1888 loses his press there; since the blink cells of step 8 most Marios take the
      ground route (13 of 14 in the last trial).
   b) In three games the hold of J11 was cut for one decision at s~1810 and the jump ended between the pairs. The
      code there is the same as at s 278-290, the end of the first brick row, which was "no A"; my small J11 cells
      did not reach the decision (it fell between two of them) and the brick-row cells won. More and heavier small
      cells did not help in replay (the code simply cannot be told apart in those games).
      -> the first two jump zones are merged: A from s=140 to s=332, so the brick row is "A" too and both places agree.
      At the start of the level this means A stays held on the bricks and during the drop to the foot of pipe 1,
      where Mario then waits for a random release before he jumps; most games did exactly that already.
2. Pit 1: a random A press in the 4-5 decisions before the take-off (x 1074-1090) makes a short hop into the pit
   (3 deaths in steps 1-8), and one game with a camera lag of 146 pressed behind the edge.
   -> the pit-1 zone starts at s=919 instead of 947 (press at x~1044-1060, full jump). A random hop from x>=1032 is
   now simply continued into the full jump; the window in which a random hop is fatal is about half as long.
3. Valley behind the first stairs: one game (lag 118) stood there until the time limit, 0.68 away from the nearest
   valley cell. The recorded "phases" of a stay turned out to be one fixed point (they differ by 0.1; the 8-decision
   cycle I had seen was the network's own jump attempts), while different stays lie 0.5-2 apart.
   -> one cell per recorded stay (6 stays, vote 40x) plus the 8 templates of the stay in which Mario kept jumping
   (5x each), radius 0.85 instead of 0.75. Replay: A in 97-100% of the decisions of all 6 stays. Side effect seen in
   replay: in the pipe-2 corridor these cells give A for 1-2 decisions while Mario is in the air at x 640-700; A is
   released again by the corridor cells before he lands (no recorded decision at the landing changes).
4. Second stairs: all 15 Marios who stood against the last step at s <= 2274 read "no A" and crossed the pit; the
   two who stood at s=2280 (lag 125) pressed A while standing and fell in. -> "no A" up to s=2285 (was 2282).
5. The freed units give the final stairs one cell per 16 px again. 241 of 256 units used.

Checks: zone table on all recorded decisions (11 calls): every zone at 0.94-1.00 except the known ones (corridor
before pipe 3: Mario standing at its foot; the free blink stretch). forward() reproduces codes and actions.
Trial result of exactly this network: 2057.83, 9 games at the flag (call 011).
Not solved: the Goomba pair at x~1790 in the light blink phase (6 deaths in the trial), the second pit for very
small or very large camera lags (2), random actions early in the level (~9).
