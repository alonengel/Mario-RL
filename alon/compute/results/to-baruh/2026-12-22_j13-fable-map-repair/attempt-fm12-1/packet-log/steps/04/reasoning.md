# Step 4 - one more weight: no "left + A" in the middle of the hop onto pipe 2

Starts from step 3 (score 1547.3; the pit-2 edit did what was predicted: 0 deaths in the pit instead of 4, and every
game is identical to the baseline up to x 1318).

## The fatal decision before pipe 2
The largest group of deaths is still at x 675-702 (6 of 30 games): Mario comes down beside the Goomba that walks
between pipes 2 and 3. Following the games back, the outcome is decided in the hop towards pipe 2 (3 cells high, left
edge at x 608), at the decision taken on the way up at row 8, x 571-580:
* no button / right (A released): the hop tops out and Mario lands on top of the pipe (games 0, 4, 9, 11, 13, 15, 26,
  27), or he bumps into its side, drops back and retries (17, 18). From the top he takes a second, deliberate jump.
  Only 1 of these 10 dies at the Goomba.
* right+A+B from a jump started early (2, 3, 24, 25): he bumps the side and retries; none dies there.
* left + A (games 1, 6, 12, 19, 21): holding A while braking lifts him clean over the pipe in one long arc, and he comes
  down at x 660-690 next to the Goomba. 3 of these 5 die there (1, 12, 21); 6 and 19 get away.
In those five states left+A wins by very little: 0.13 over "right" in three of them (identical states: no random
action has happened yet), 0.21 in one, 0.46 over right+A in the last.

No hidden unit is exclusive to that moment (I checked all 512), and the left+A preference there is the sum of many
"rising" units. But the margins are so small that a small change on one of them is enough. Unit 289 is at 12.3-13.7 in
the five states; elsewhere it reaches half of that in 5 % of all states, and left+A is rarely the choice there.

## The edit
`8.weight[7, 289]` (left+A): +0.319 -> +0.274 (-0.045). In the five states this takes 0.55-0.62 off left+A.

## What I expect
* Offline on the 9549 recorded decisions of step 3 exactly 11 change: the five target decisions (left+A -> right in
  four, -> right+A in game 21) and six decisions of games 10 and 24 at x 3147-3154, a few pixels before the flag
  (left+A -> right+A+B, towards the flag).
* Games 1, 12, 21 should no longer fly over pipe 2 onto the Goomba; games 6 and 19 change course too (they survived
  before, so this is where the edit can also cost something). Everything else stays as in step 3 until those points.
