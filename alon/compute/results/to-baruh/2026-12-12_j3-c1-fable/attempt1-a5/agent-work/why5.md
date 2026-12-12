# Step 5 — get out of the hollow between the first two staircases

Built on the step-4 network (score 1544.8; step 3: 1463.9; step 2: 1431.5; step 1: 1412.9; baseline 1149.2).

## What step 4 did (call 004)
The one-decision delay at the low brick worked as predicted: episodes 3, 13 and 20, which had died at
x 1504 in every earlier run, now pass (x 1947, x 2008, and episode 20 reaches the flag).
One game with Mario further right on the screen (ep 21, column 39–40) was delayed one decision too many and
now dies at 1527; net effect at this place +3 / -1. Two pit deaths (ep 19 at pit 1, ep 23 at pit 2) and the two
others at pit 2 are forced random actions right after take-off; I checked that moving the take-off of pit 2 later
would trade these for deaths by a random jump inside the waiting zone, so I leave the pits alone.

## The problem treated here
Between the up-staircase (x 2144–2208) and the down-staircase (x 2240–2304) there is a hollow two blocks wide
with a wall four blocks high on each side. A Mario who walks off the top of the first staircase with A held
(no jump possible) drops into it. Episode 2 does this in every run since step 2 and then stands at x 2226
until the time limit: 1657 decisions with Q1-Q0 between -0.4 and +0.2 (median -0.05). The network simply has no
opinion there; the occasional single press gives a hop that cannot clear a four-block wall (needs A for
~8 decisions).

Three conv-3 features mark exactly this place and nothing else in the recorded frames:
ch45[5,1] (1.0 in the hollow), ch45[5,2] (0.5–1.0), ch24[3,3] (1.1). They are scene features (they do not
change when Mario hops), and outside the hollow at most one of them is on, for a few frames near the stairs.

## The edit
Unit 48 (was dead) = relu(ch45[5,1] + ch45[5,2] + ch24[3,3] - 1.5), output +3.0 x activation
(9.weight[0,48] = -1.5, 9.weight[1,48] = +1.5). In the hollow the unit is about 1.1–1.4, so Q1-Q0 becomes about
+3.3 … +4.1 for as long as Mario is in there, on the ground and in the air: press A and keep it pressed,
which is the full jump needed to get onto the down-staircase. If A happens to be held already when he lands in
the hollow, the first random "release" (2.5 % per decision) is followed by that full jump.
The threshold 1.5 needs two of the three features together; on all recorded frames outside x 2200–2240 the
unit is active on fewer than 10 frames (near the second staircase and the final staircase, where a jump is
needed anyway), with small values.

## What I expect
Episode 2 leaves the hollow within a few dozen decisions and continues to the second staircase / the third
pit; nothing else should change (the unit is 0 everywhere else). Score +0 … +30 on these 30 games; the point is
the unseen games, where every Mario that drops into this hollow would otherwise stay there until time runs out.
