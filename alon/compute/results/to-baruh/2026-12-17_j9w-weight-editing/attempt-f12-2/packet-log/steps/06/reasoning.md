# Step 6 - tip the network's own near-tie at the two Goombas near x = 1530

## What step 5 did (call 005, score 1097.7; step 4: 1060.4)
Rising along pipes 3 and 4 now keeps A held (offline 64 cut jumps of 168 rising decisions; the two games that
died hopping at pipe 4 go on: episode 7 898 -> 1416, episode 24 898 -> 2023). Games reach the later
obstacles at other moments, so several moved both ways (1: 1124 -> 1518, 21: 708 -> 1522, 12: 1134 -> 707,
17: 1412 -> 704). Net +37.

## The failure addressed now
4 of 30 games (1, 5, 18, 21) now die at x = 1518-1524, and 3 did in call 004 (3, 4, 5): the two Goombas that
walk in front of the hill after the second pit. In all 7 Mario is on the ground with A released (I read his
height from the pictures: row 66 = ground) and simply walks into them choosing action 0 or 3.
The network does have a jump for this spot: in the games that pass (11, 24) it presses action 7
(left+A) on the ground at x = 1498 and flies over both Goombas. But the choice is a coin flip:
  deaths:  best A action (7) minus best action without A = -0.9, -1.2, -1.2, -1.1, -0.9, -0.8, -1.5, -2.4, -0.1
  passes:                                                   0.0, +0.3, +2.4, +1.9, +0.2, +0.6, +2.1
It does see the Goombas: unit 122 ("enemy very close ahead") rises to 7-15 on the last 2-4 decisions,
while unit 432 ("trouble") is far below zero (pre-activation -27 to -37) - it sees the enemy and stays calm.
E = pre122 - pre432 is 38-51 on the ground decisions before these deaths. Elsewhere it is lower: at most
23.5 in the fatal first-Goomba approaches (where pre432 is positive and the step-2 reflex must stay in
charge), at most 23.3 in clean passes over the first Goomba, and 57-70 at the top of the jump over these
two Goombas.

## The edit (4 spare units: 7, 96, 276, 150; silent in calls 000-005)
All four get the input row (row122 - row432) with shifted biases, ReLU(E - 35), ReLU(E - 38), ReLU(E - 52),
ReLU(E - 56), and output weights on the five actions that hold A (2, 4, 5, 7, 9) so that together they add
   +3 for E between 38 and 52, ramping from 0 at 35 and back to 0 at 56.
The same +3 for all A actions leaves the choice among them to the network (it picks 7 here).

## Why these numbers
- +3 covers every losing margin seen (-0.1 to -2.4) but is small against a deliberate choice.
- Band 38-52: all ground decisions before the deaths are inside it; the top of the jump in the passing
  games (E 57-70) and their descent (E below 36) are outside, so the games that already pass replay unchanged.
- Offline, on calls 000, 002, 004, 005 the greedy action changes only at these Goombas (22 decisions) -
  in call 005 only in the four games that die there: 1 and 18 would press 7 at x = 1500, 21 at x = 1505
  (2 decisions before contact, as in the passes), 5 only at x = 1518 (probably too late).

## What I expect
Episodes 1, 18 and 21 jump the two Goombas and go on toward x = 1660-2000; episode 5 probably still dies.
The other 26 games replay exactly. Expected score about 1105-1140.
