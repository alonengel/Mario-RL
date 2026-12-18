# Step 2 - design 2 (work/design2.py -> work/try2.npz)

Step 1 scored 2136.6 with 12 of 30 finishes. I went through all 18 deaths in its trace.

## What killed Mario in step 1
| where | games | what happened |
|---|---|---|
| in front of Goombas (x 295, 693, 1513, 1786, 1945, 1952) | 7 | a forced random A started a 1-decision hop; my rule only held A for enemies 0-3 cells ahead, so the hop came down right in front of enemies that were 4-5 cells away |
| pit 2, x 1376 (3 wide) | 5 | 2: a forced random release on the 2nd/3rd decision of the jump; 3: a random hop 2-3 cells before the edge that came down in the pit or on its edge |
| pit 1, x 1104 | 1 | random hop landed on the last ground cell; "stand for one decision first" made him walk off |
| x 2012 | 3 | no random action involved: the full jump over the first Goomba pair lands exactly where the second pair (6 cells behind) arrives |
| x 1527 | 2 | jump started under the single brick at x 1504: head bump, down between two Goombas |

Measured from the trace (flat ground, full speed): A for 1 / 2 / 6 / 7 decisions = 6 / 7 / 11 / 12 decisions in the
air = 42 / 49 / 77 / 84 px. After letting go he stays up about 5 more decisions, during which an oncoming Goomba
comes about 3 cells closer. A Goomba touched while Mario is falling is stomped; touched while standing or rising kills.
Also: after a random A at the moment of landing, step 1 pressed A for 16 decisions on a stair step without effect
(A was held), until a random release freed it.

## Changes (the network layout is the same: detectors in conv 1, copy in conv 3, gated rule units in Linear 6)
1. Enemy hold: while rising, hold A if an enemy is 0-2 cells ahead (as before) OR 3-5 cells ahead (new, weight 5),
   in my row or up to 6 rows below. A hop that I did not choose now becomes a jump that clears those enemies.
2. New "let go" unit with output weight -50: rising, enemy 0-2 ahead, another one exactly 6 ahead, none 3-5 ahead,
   no solid in ground row 10 in the next 5 columns, no pit near -> release. Mario then lands between the two groups
   (the near one is behind him, the next one about 3 cells ahead) and jumps again. The "open ground" condition keeps
   the pipe corridors as they were (there the far Goomba is behind a pipe; that part worked 28 of 28 times).
3. Pit press one decision later: a new detector G1 sits on the cell where Mario stood one decision ago; the unit
   presses when the next column already had no ground then. He takes off 0-7 px before the edge instead of 9-16,
   so the 2-wide pits need only one decision of A and the 3-wide one 2-3 instead of 3-4 (fewer decisions in which a
   random release kills him). It also still fires when his centre is already over the edge but he has not dropped.
4. Pit hold: hold A while rising if a pit is in my column or the next 3 (was: next 1), so a random hop 2-3 cells
   before a pit becomes a full jump across it. Not when a solid cell is right below-ahead of me: that is a hop up
   the staircase before pit 3, where a full jump from a standstill would end in the pit.
5. Wall press now needs 3 equal rows (now, -1, -2), so after every landing there is one decision of release on the
   ground before a wall jump; that removes the stuck-with-A-held case. The wall press and the wall hold are now
   computed inside conv 1 (they only need the 3x3 neighbourhood) and each uses a single ungated Linear-6 unit.

Units: 2 + 121 press + 66 pit press + 121 enemy hold + 121 pit hold + 55 let go = 486 of 512.
Checked with forward(): the network agrees with an independently written boolean version of the rules on all
recorded maps of calls 000 and 001 and on 100,000 made-up maps. On the recorded maps of step 1 it decides
differently in 215 of 9614 decisions, all of the intended kinds (later wall/pit presses, extra holds after random
hops and before pits, 13 let-go's at x 1945-1955).

## What I expect
Fewer deaths after random hops and at the pits, and most games passing x 2012. The brick at x 1504 is unchanged
(about 1 game in 10 dies there) and a random release in the first decisions of the 3-wide pit jump still kills.
Guess: 2500-2800, 18-23 finishes. Risk: the later pit take-off and the let-go are untested in play.
