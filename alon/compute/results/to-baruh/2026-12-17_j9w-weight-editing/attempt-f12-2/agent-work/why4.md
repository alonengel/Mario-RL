# Step 4 - late-doom press: jump when the enemy is about two decisions away, even without the cue peak

## What step 3 did (call 003, score 1034.2; step 2: 946.5)
Pipes 3 and 4 are now left within a few decisions. Of the 5 deaths at the foot of pipe 3, four go on
(episode 1 -> 1124, 7 -> 898, 16 -> 1435, 19 -> 1435; 13 still dies, as expected); episode 18 passes pipe 4
(898 -> 1433). Some games that passed before now arrive at other moments and end elsewhere
(5: 1952 -> 1524, 10: 1111 -> 710), which is the usual scatter. Median 756 -> 1129.

## The failure addressed now: the two first-Goomba deaths that step 2 left (episodes 0 and 8)
I located Mario in the pictures (ground = row 66). In both games he is on the ground, the step-2 reflex
releases A as designed (action 3 at x = 271 / 282), and then he keeps choosing 3 until the Goomba hits him:
the reflex presses again only when the network's own Q[4]-Q[3] exceeds 3.7, and here it stays at
+1.2 ... +3.0. Meanwhile the doom signal S = pre122 + pre432 keeps growing:
  episode 0: S = 30.4 (release), 41.3, 51.2 (dead two decisions later)
  episode 8: S = 36.1, 37.9 (release), 47.9, 42.6 (dead)
In the four games that step 2 saved the press came at S = 29.6-38.6, on the decision after the release.
So S above about 38 means "A has had time to be released and the Goomba is one or two decisions away".

## The edit (one more spare unit)
Unit 109 (silent in calls 000-003, largest pre-activation -3.4) gets the same input row as the step-2 gate
(row122 + row432) with bias such that it computes ReLU(S - 38), and one output weight: W9[4,109] = 1.5.
Q[4] += 1.5 * (S - 38) for S > 38. Nothing else changes.

## Why these numbers
- Threshold 38: above every release decision seen so far (22.9-37.9), so the release still happens first.
- Slope 1.5: at S = 41.3 it adds 5.0, enough to beat the 3.7 margin plus the weakest wish (-1.9 after
  the step-2 bonus); at S = 48-51 it adds 15-20.
- On the recorded states of call 002 the unit fires in 5 states, all in the episodes 0, 7 and 8, and changes
  4 decisions: episode 0 presses at x = 279 (2 decisions before the Goomba), episode 8 at x = 292 (1 decision).

## What I expect
Episode 0 survives the first Goomba; episode 8 perhaps (the jump starts only 12 px before contact).
All other games replay exactly as in step 3 unless the unit fires somewhere new. Score about 1050-1080.
