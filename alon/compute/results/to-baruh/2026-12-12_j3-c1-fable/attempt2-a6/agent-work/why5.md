# Step 5 — make the "pit is still far" unit of step 1 stronger at its edge

## What step 4 showed (call 004, score 1410 — the best so far; step 2 was 1390, step 3 1236)
- The step-4 unit did what it was built for: decisions spent stuck at the foot of pipe 2 fell from 454 to 77
  (games stuck there for 10+ decisions: 9 -> 2), and with it the games in which Mario stands displaced on the
  screen at the first pit fell from 7 to 2. As a knock-on effect the waits at pipes 3 and 4 also dropped
  (459 -> 325 and 254 -> 174 decisions).
- The remaining deaths are spread out (2–5 games per hazard) and most of them involve a random action or an enemy
  the network barely sees. I looked for another clear, repeated mistake that a "forbid A here" unit could remove
  and found only a small one, at the pits.

## The weak spot
The unit from step 1 keeps Mario on the ground until the first pit is close enough for a full jump to clear it
(a take-off at x <= 1039 lands in the pit, x >= 1041 is the first that survived). Where the unit fades out (pit
edge at picture column 58–59, unit activation 0.4–0.8) it only subtracts 2–4, while the network's own "jump now"
is already +3 … +4 there. Step 4 contained the case I was afraid of: game 12, where Mario stands a little further
left on the screen than usual (column 38.3 instead of ~39.5–40), took off at x = 1041 with Q[1]-Q[0] = +0.15 while
the unit was still at 0.74. That is the very last x that works; a game with Mario one more pixel column to the
left would jump at x ~1038 and die. The same marginal take-offs happen at the second pit at x 1330
(+0.55, +0.57 with the unit at 0.2–0.3), 2 px inside the safe window.

## The edit
Only one number: `9.weight[1, 0]` from -5 to -8 (hidden unit 0, the "pit is still far" unit). Its input weights and
bias are unchanged, so it is active in exactly the same frames as before, just 1.6 times stronger.

## What I expect
- On the step-4 frames 7 decisions flip from "jump" to "walk", all of them take-off decisions at the fading edge of
  the unit: first pit x 1041, 1047, 1049, 1060; second pit x 1330 twice (and one +0.02 that was a coin flip).
  In each case the take-off moves one decision (7 px) later, to a point where the unit is 0 and the network's own
  signal was positive in all 22 games (+0.1 … +2.8 on the first decision, +2.5 … +8 after that).
- So the earliest take-off at the first pit moves from x 1041 to about 1048, and at the second pit from 1328–1331
  to 1335–1338 (the safe window there is 1328–1373). A later take-off also needs less air time, so one random
  release fewer is fatal.
- Nothing else changes: the unit is silent away from the two pits (checked in step 1).
- This is a safety margin, not a new behaviour: I expect the score to stay where it is within the game-to-game
  noise (the six affected games are re-shuffled after the pit), roughly 1350–1480, with pit deaths equal or lower.
