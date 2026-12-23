# Step 3 — repair the pit-2 zone that never fired, restore the pipe-3 timing

Step 2 scored 1148 (step 1: 840). From its trace:
- The later press at pipe 2 works: every game whose jump was not disturbed by a random action came down on the
  corridor Goomba (heights ...29, 9, then the bounce 11, 14). The 5 deaths left at x 679-697 all had a random action
  that either pressed A one decision early (2) or released A during the rise (3).
- 21 games died at x 1431-1439 = in pit 2, with no A pressed at all. My mistake: I had made the pit-2 zone 14 px wide,
  i.e. one single place cell. Every cell also responds a little to its neighbours' places (its radius is 1.8 x the
  distance to the next cell), so in the vote the one "A" cell (0.97) lost against the two "no A" neighbours
  (0.81 + 0.30). The check I ran before scoring only looked at decisions more than 8 px from a zone edge, so it
  could not see a zone narrower than 16 px. Zones of two or more cells do not have this problem (the edge sits where
  both sides are equally strong), and all of them fired as designed.
- Pipe 3: I had moved the zone start from s=596 to 588 to keep Mario's standing position inside. Side effect: the last
  decision of the stomp bounce (Mario still 11-14 px up, s 590-598) now presses A in the air, A is then held on
  landing and nothing happens until a random action releases it (waits of 12-75 decisions). During the wait the two
  Goombas of the next corridor change position, and 8 games died at x 819-823 or at the foot of pipe 4. In step 1
  (start 596) 5 of 7 jumped at once and then met those Goombas safely.

Changes (same construction, 117 place cells, templates averaged over the three recorded calls):
| zone | step 2 | step 3 | why |
|---|---|---|---|
| J4 foot of pipe 3 | 588-626 | 600-626 | bounce decisions (s 590-598) stay "no A"; Mario's standing position is s 604-610 for the usual lag of 112-118 |
| J7 pit 2 | 1225-1239 (1 cell) | 1221-1247 (2 cells) | so that it fires; gives 2 (sometimes 3) decisions of A = a hop of ~90-105 px landing at x~1436-1470, still before the take-off for the two Goombas |
New check before scoring: for every zone, the share of recorded decisions inside it (3 px from its edges) that get
the designed action. All 17 zones are at 0.93-1.00, the pit-2 zone 41/41.

Expected: the ~21 games that reach pit 2 should now cross it and try J8 at the two Goombas (press at x~1476-1494,
never tested). If J8 works they run into unknown level (default: hold A, release on a stripe) and record it.
If J8 fails they die near x 1520-1540 instead of 1433. Fewer deaths between pipes 3 and 4. Mean maybe 1300-1500.
