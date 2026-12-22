# Step 7 - two traps of the "silent" states: the left screen edge (unit 204) and the valley between the stairs (unit 487)

Starts from step 6. Step 6 scored 1700.7 (step 5: 1801.7), but its target did what was predicted: games 0 and 25 now
release A in the fall at x 1774, jump on landing and both reach the flag. The lower total comes from games that
diverged elsewhere (first differences at x 409-419: A released in the fall towards pipe 1, which then lets Mario clear
pipe 1 directly) and then met the fixed random actions in other situations. A total over 30 games moves by more than
100 from such divergences alone, so I judge edits by what happens at the decisions they were made for.

## The traps
When Mario stops advancing the hidden layer goes almost silent and the 12 Q values lie within a few tenths; one or two
left-over units then decide, and some of these states never change again. Games lost this way so far: baseline 2 of 30,
step 3: 2, step 4: 2, step 5: 1, step 6: 1. Two kinds repeat:
1. Left screen edge. After a failed attempt at the stairs (x 2354-2370) or at the last pipe, Mario drifts left with
   left+A+B until he stands at screen column 0-3; there the only active unit is 204 (2.5-4.4) and the choice is "A" or
   "no button" for ever (x 2286 in steps 3, 4 and 6: the identical picture each time; x 2811 baseline; x 2829 step 4).
   Unit 204 is on in 98 % of all column-0 states and 75 % of column-1/2 states. Its output weights favour left / idle
   (left +0.107, no button +0.096) and are lowest for right+B (-0.067).
2. The valley between the two staircases at x 2208-2239 (2 cells wide, 4-high walls). Mario stands in its left cell
   with only unit 487 active (12.2-14.9) and left+A+B ahead by 0.01-0.3, or hops there with left+A+B on the way up and
   never reaches the top of the right wall (baseline game 17, step 5 game 10).

## The edits
* `8.weight[3, 204]` (right+B) -0.067 -> +0.183. In the edge states right+B then leads by 0.2-0.6: Mario walks back
  to the right with A released and gets a fresh attempt.
* `8.weight[4, 487]` (right+A+B) -0.181 -> -0.136. In all valley states (standing in either cell, and rising at rows 9,
  8, 7) right+A+B then leads by 0.1-0.3: walk to the right wall, and once A has been released by a random action,
  jump and hold A all the way up. Unit 487 is 6-10 in most blocked states at pipes, where right+A+B is behind by
  about 0.6, so the back-off there is mostly left alone.

## What I measured before logging this (two trial calls)
* Trial with the unit 204 edit only (call 007, score 2065.6, 9 flags): game 11 spent 376 decisions at column 0-1 near
  the last pipe, choosing right+B, came back and reached the flag. But 4 games ended in the valley (x 2226-2229, time
  limit) - with more games now getting that far, the valley became the main loss.
* Trial with both edits (call 008, score 1913.9, 9 flags) = this step's network: no game ends in the valley any more;
  the three that enter it in both trials get out (2229 -> 2466, 2227 -> 2466, 2227 -> 2761). Offline, the unit 487 edit
  changes 6544 valley decisions of the trial-007 trace to right+A+B and 18 decisions before x 1000.
* Cost seen: unit 487 is weakly on (about 2) in the first decisions of a game, where right and right+A+B are 0.05
  apart, so several games now start with a jump and diverge from the first second on. I see no systematic harm in
  that, but it reshuffles which games meet which random action (the total fell from 2065.6 to 1913.9 while the
  targeted games improved).

## What I expect
Score 1913.9 on the 30 test games (already measured). On other games: time-limit losses at the left edge and in the
valley should mostly disappear; what remains is one loop on the final staircase (game 10, x 2978) that I have not
solved.
