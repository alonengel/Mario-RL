# Step 4 — the "?" block cluster and the two staircases

## What step 3 showed (score 1420.7; 18 of 30 games past the pipes, 6 reached the staircases, best x 2473)
* The pipe section is back to the step-1 behaviour. The remaining losses there are random jumps before a jump
  interval (5 games) and the one-decision window for the jump over goomba 2 (4 games).
* Goombas 7/8: the take-off just past the low brick worked in every game that arrived on schedule; Mario lands on the
  brick row at x 1600-1632.
* The jump from the bricks onto the high "?" block does not work: it needs a take-off between x 1622 and 1625 (earlier
  he hits the block's side, later he has already run off the bricks). 10 games died at the koopa or at goombas 9/10.
* When Mario simply runs off the bricks he comes down on the koopa and stomps it (8 of 8). Two games that then happened
  to jump at x ~1745 rose between "?" blocks 2 and 3, landed on block 3 and let goombas 9/10 pass underneath. Any
  take-off between x 1739 and ~1776 does that.
* The jump just past the low brick at x 1888 carried all 6 games over goombas 11-14 to the first staircase.
* Staircases: 2 games fell into the gap of staircase 1 and stood there until the time limit (the network said "no A",
  and a random one-decision hop is too low for the wall); 4 games climbed staircase 2 by random releases and walked
  into its pit.
* **Look-alike screens are the main obstacle now.** Pipes, stairs and single blocks hardly change the code; the
  background (period 768 px) dominates. Groups of places with nearly the same code (distance 0.5-1.0):
  - start screen = foot of pipe 4 = top of staircase 2 (all need A: fine);
  - camera 846-892 (in the air after pipe 4) = 1617-1663 (the place of the new jump) ~ 79-117 (the run-up to the first
    jump, where an A would be fatal; this one is 1.4-1.8 away);
  - camera 546-690 (landing after pipe 2 ... pipe 3) = 2090-2230 (gap and descent of staircase 1, foot of staircase 2).
  Places in one group must get the same action, so the route at the staircases has to reuse the actions of the pipes.

## Changes (194 landmarks up to camera 2358)
* removed: the jump from the brick row (1494-1580).
* new 1617-1716 (take-off x ~1742-1766): between "?" blocks 2 and 3 onto block 3. Its look-alike 846-892 gets A too
  (Mario is in the air there and it is released 2 decisions before the pit-1 press). Both use a small radius (1.4) so
  that they do not vote in the run-up to the first jump; on the recorded games this adds no unwanted A there
  (4 of 120 games, the same as the step-3 network).
* 560-745 instead of 560-652: after pipe 3 A stays held until just before pipe 4 (Mario is in the air, then on empty
  ground). This is needed because the same screens are the descent of staircase 1 and the foot and steps of staircase 2,
  where A must be held so that a random release makes him jump.
* new 524-538: Mario is high above pipe 2, A does nothing; the same screens are the top of staircase 1.
* staircase 1: 1954-2046 = running jump from x ~2079-2091 (just past the low bricks) onto the top, and A held at the
  stuck positions on the steps; 2075-2090 = first decision after landing on the top: jump over the gap.
* staircase 2: 2105-2290 A held (stuck positions), 2290-2307 no A, 2307-2358 A: after the standing jump from the third
  step Mario drifts right, A is released, he lands on the top, and the new press there should carry him over the pit.
  This is the same pattern as "release, then press at the foot of pipe 4", which these screens look like.
* The gap of staircase 1 keeps "no A": its screen is the same as the last screens before Mario lands behind pipe 2,
  where A must be released (with A there, 48 of 90 recorded games would press too early at pipe 2). A game that falls
  into the gap stays there.

## Checks
Per interval on all 25,514 recorded pictures; and for the places where a wrong A is fatal I counted recorded games with
at least one A: run-up to the first jump 4/120, landing behind pipe 2 8/90, before pit 1 0/35, before pit 2 0/34 —
identical to the step-3 network. Stuck positions on the staircases now get A (foot of staircase 2: 153/153 frames).

## What I expect
More than half of the ~16 games that reach the bricks should now pass goombas 9/10 and reach staircase 1 (x 2130+).
The staircases are slow (they wait for random releases) and partly guesswork; some games should cross the pit of
staircase 2 and show the level beyond x 2480. Expected score 1500-1800.
