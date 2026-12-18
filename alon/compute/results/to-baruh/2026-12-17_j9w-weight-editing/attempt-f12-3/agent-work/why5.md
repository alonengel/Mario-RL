# Step 5 — no air brake in the flight over pipe 2

## What step 4 showed (call 004, score 896.4; step 3: 824.1; baseline 758.8)
- Pipes: waits are short now (pipe 3: 8-13 decisions, once 19 and 24; pipe 4: 8-12), nobody died standing at a pipe.
- The re-arm band did what I described in 4 games (6, 10, 21, 24 now pass the goomba after pipe 2) and cost 2
  (episodes 2 and 20, which walk slowly there, lost their jump). Net: deaths between pipes 2 and 3: 12 -> 11.
- Where the 30 games end now: first goomba 6; between pipes 2 and 3: 11; first pit 5; second pit 2;
  x 1234-1245: 2; x ~1522: 3; x 1784: 1.

## Why 11 games still die between pipes 2 and 3
I compared the games that pass with the games that die, in the flight over pipe 2 (x 600-640):
- Pass (3, 4, 10, 26): one L+A decision at x 615-617, then R+B. Their x goes 615, 626, 637, 649, 661, 673
  (12 per decision); they land, press R+A+B at 673 and jump the goomba.
- Die (0, 5, 12, 13, 15, 22, 23): two or three L+A decisions in a row (x 609-616 and 620-627). The second one
  slows Mario to 8-9 per decision (637, 645, 654, 662, 671, 680); he comes down later and lands right in front of
  the goomba, with no decision left to jump it.
- Over all five traces, counting fast passes over pipe 2: two or more left-decisions: 32 died / 9 passed;
  one: 6 died / 20 passed; none: 18 / 24 (most of these are slow passes after a standing jump).
- One L+A decision costs 1 pixel (615 -> 626 instead of 627), so a single brake and no brake are the same flight.
  The harm is the second brake. Whether it happens is an accident of where the decision grid falls: braking is
  preferred in a zone about 15 pixels wide, by only 0.1-1.4, and games whose first decision falls at x <= 614
  get a second decision inside the zone.
- The brake comes from one scene-specific unit. Unit 329 is active almost only around pipe 2: 11.7-16.9 at 26 of the
  30 brake decisions, ~0 after x 660, and at most 8.6 at any left-decision earlier in the level (five trace
  check). Its output weights are the ones that lift L+A and L+A+B there.

## The edit (on top of step 4)
One more spare hidden unit (354) gets `7.weight row = row329`, `7.bias = bias329 - 9`, so it computes
relu(pre329 - 9); its `9.weight` column is -0.5 for the four left actions (L, L+A, L+B, L+A+B), 0 elsewhere.
At the brake decisions this is -1.4 to -4, against margins of 0.1-1.4.

## Offline check on the recorded step-4 states
- 27 of 2,961 choices change, all of them at x 596-645: L+A -> A (18), R+B, noop, up, R+A+B; L+B -> R+A (2).
- Nothing changes before x 596 (the threshold 9 is above the unit's level there) or after x 645.

## What I expect
- The seven "two brakes" games fly like the "one brake" games: full speed, land at ~665, jump at ~673.
  One-brake games died 6 times in 26, two-brake games 32 in 41, so I expect about 4 of the 7 to be saved;
  deaths between pipes 2 and 3 should fall from 11 to about 6-7.
- Those games then meet pipe 3, pipe 4 and the first pit, where 5 of 13 died in step 4, so the gain per saved
  game is a few hundred pixels: +50 to +80 on the score if it works.
- Risk: a flight with no brake at all could overshoot onto the goomba. The only fast no-brake flights I have
  (episode 18: passed; episode 14: died after an unusually long A hold) do not settle it.
