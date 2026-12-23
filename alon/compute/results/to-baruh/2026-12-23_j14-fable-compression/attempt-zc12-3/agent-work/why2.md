# Step 2 — extend the route over pipe 4 and the two pits

## What step 1 showed (score 873.8; 25 of 30 games reached pipe 4 at x 898)
* The route to pipe 3 works as planned in most games. Five games were lost earlier: one by a random jump just before
  the first jump interval, the others because Mario came down into a jump interval already holding A (then he cannot
  jump and waits at the foot of a pipe until a goomba arrives).
* Almost every game ended at the foot of pipe 4. I had expected random hopping there, because that screen had never
  been seen. Instead the network answered "no jump" with full confidence: **the scenery repeats every 768 px (hills,
  bushes, clouds), and the code hardly notices a pipe.** The screen at the foot of pipe 4 (camera 780-805) and the
  first screen of the level (camera 12-37) differ by only 0.3-0.5 in code distance, about as much as two pictures of
  the same place. So these two places cannot be told apart and must get the same action.
* One game got over pipe 4 by a random action and reached x 1435 (it fell into the second pit). That single game
  gives the code of every screen up to camera position 1304.
* Camera positions of the new pictures were first inconsistent by +-5 px between games; I re-aligned all pictures to
  one sharp panorama (now consistent to 2 px). The stuck positions vary by up to 18 px between games (Mario is not
  always at the same place on the screen), so the jump intervals at the pipes are now wider than the stuck range.

## Changes
Same construction as step 1 (scene landmarks = measured mean codes, each voting for "A held" or "no A"), now 106
landmarks up to camera position 1304. Camera intervals with A held:
* 0-54 (new): the first screen, because it is indistinguishable from the foot of pipe 4. Mario makes one extra jump at
  the start; harmless.
* 142-224, 274-292: unchanged (first goomba via the brick row, hop over pipe 1).
* 314-352, 456-506, 560-652: the feet of pipes 1, 2, 3, widened to cover all observed stuck positions. The interval of
  pipe 2 starts 12 px earlier, so that Mario jumps while still running; a running jump carries him over the pipe
  (a standing one puts him on top of it, and then he comes down into the next interval holding A).
* 762-822 (new): foot of pipe 4. Mario arrives running on the ground, so A is a new press and he jumps up the face.
* 916-1004 (new): one long jump over pit 1 (take-off about x 1034-1058, the pit is 1104-1136).
* 1204-1292 (new): one long jump over pit 2 (take-off about x 1322-1346, under the high brick row; pit 1376-1424).
  Between the pits Mario runs under the low blocks; the two goombas that come down from the bricks should still be
  overhead when he passes.
* The pseudo-random fallback for unseen scenery now mixes 16 code numbers with alternating signs (the old one changed
  too slowly), and its weight is small (0.15) so it cannot override a landmark.

## Checks
On all 11,264 recorded pictures the network takes the intended action in 98.9 % of them; the errors are within a few px
of an interval edge. Leaving one game out when building the landmarks gives the same result for that game.
The part beyond camera 808 rests on a single game, so it could not be cross-checked.

## What I expect
Most games should pass pipe 4. The two pit jumps are designed from one recorded game and from my guess of where Mario
lands after pipe 4, so I expect losses there; a fair guess is that a third of the games reach x > 1450, where the
unknown part starts. Expected score 1000-1300.
