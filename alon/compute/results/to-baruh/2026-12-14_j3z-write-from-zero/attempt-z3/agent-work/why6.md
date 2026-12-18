# Step 6 — no waiting decision after a landing where Mario is known to stand already

Step 5 scored 2720.6 (20/30 flags). All 10 lost games are started by a random action; in 6 of them the final cause is
the same: Mario comes down 10-30 px in front of an enemy (forced jump under bricks before a pair: games 0, 25, 10;
bounce after a stomp at the 4-Goomba group: games 13, 15; forced press in the landing decision: game 11), and one
(game 14) lands on the last pixels before the 3-wide pit. Since step 1 the network waits one decision after every
landing before a standing trigger may fire ("F -> 0"), because a press while Mario is still a few pixels in the air
is lost (A is then held and nothing happens). That wait costs about 9 px of the distance to a walking Goomba, and
a jump needs about 17 px, so a landing closer than about 27 px to an enemy was deadly.

## Measurement (trial call 005, work/probe.py, work/landing3.py)
To know when the wait is needed I scored once, as a trial, the step-5 network with one extra unit that presses A at
every landing observation, and counted in the trace whether a jump started (next observation one row higher).
Landings sorted by Mario's rows in the three frames before (rows above the landing row):

| frames 0,1,2 above the landing row | pressed | jump started |
|---|---|---|
| x,>=2,1 (came down a row per decision; also after a head bump: 35 of 35) | 478 | 474 (99 %) |
| 1,1,1 on the ground row (bounce after a stomp, step down to the ground) | 16 | 16 |
| 1,1,1 on a block or stair step | 35 | 11 |
| 2,1,1 | 24 | 17 |
| 1,2,1 (tiny hop) | 10 | 2 |
| last decision fell 2 rows (x,x,2) | 72 | 19 |

So after a fast landing, and after a bounce landing on the ground, Mario already stands at the landing observation
and the wait is not needed; after the other kinds it is.

## H. What is written into the weights
- conv1 `FAST` (centre = cell above the feet): Mario there in frame 2, not there and not on the feet row in frame 1,
  not there in frame 0: ReLU(M3[below] + M2[row] - M1[row] - M1[below] - M0[row] - 1). This is the first line of the table.
- conv1 `SLOW1`: Mario one row above the feet in frames 0, 1 and 2.
- hidden `jumpE` = ReLU(T2 - 10 F + 10 FAST): the enemy trigger now fires at a fast landing. Walls and drops stay in
  `jump` = ReLU(T1far + T1tall + T1step + T3 - 10 F) with the wait (nothing is gained there).
- hidden `bnc{x}` = ReLU(Mg(10,x) + SLOW1 + (T2 - T2m1) - 2), weight +10: bounce landing on the ground row with an
  enemy within 2 columns -> jump at once (T2m1 = T2 minus 1, so the bracket is 1 for any number of enemies).
- hidden `pitnow{x}` = ReLU(Mg(10,x) + PIT(12,x+1) + FAST - 2), weight +10: fast landing in the last column before a
  pit -> jump at once (a decision later Mario can be past the edge; that killed games in steps 1 and 5).
- hidden `letgo` = ReLU(8 REL1 + T2p - 8), weight -10: one decision after a fast landing (rows r-2, r-1, r, r) with
  the enemy trigger on in frame 2 (`T2p`) Mario is still on the ground -> the press was one of the 1 % that came too
  early; let go once so that the next press works.

## Check
Hand-made maps: work/test6.py (32 cases) and the earlier files. On the 12804 recorded decisions of call 004 the new
network presses at 10 landing observations where step 5 waited: the five lost games 0 (x 2746), 10 (x 1927),
13 and 15 (x 2003, bounce in front of the second pair), 14 (x 1361, last column before the pit), and games 0, 6, 19,
26, 28 at landings in front of an enemy that they survived with the wait as well. Nothing else changes.

## Expectation
The fatal distance in front of an enemy shrinks from about 27 px to about 17 px for these landings, which is about
a third of such deaths; on these 30 games I expect 1-3 of the five games to get further, score about 2750-2850.
Risk: games 19, 26 and 28 now jump one decision earlier and continue on a shifted path.
