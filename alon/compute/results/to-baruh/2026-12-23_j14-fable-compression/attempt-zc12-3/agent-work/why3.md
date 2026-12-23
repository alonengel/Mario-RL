# Step 3 — repair the pipe section, pass goombas 7/8 and the "?" block cluster

## What step 2 showed (score 1180.6; 14 games ended at x 1523-1529, 9 at x 823-871)
* **Pipe 2 → pipe 3.** Starting the pipe-2 jump 12 px earlier (my change in step 2) was a mistake. Mario then clears
  pipe 2 without touching it, lands 10-20 px later than before, i.e. after the next jump interval has begun; A is
  then already held when he lands, he cannot jump, and he waits at the foot of pipe 3 (12 games; 9 of them died
  there or right after). The 9 games that touched the face of pipe 2 as in step 1 all went through to x 1523+.
  → the pipe-2 interval starts at camera 466 again.
* **Pit 1 and pit 2** worked as designed in every game that reached them on schedule (take-off x 1051 and 1327-1339,
  landing x 1200 and 1480).
* **Goombas 7 and 8** kill Mario at x 1523-1529: he lands at x ~1480 and meets them under the low brick at x 1504-1520.
  The only clean take-off is between x 1498 (after that his head no longer reaches the brick) and x 1512 (goomba
  still more than 28 px away). The game that did this by chance (a random action) flew over both and landed on the
  brick row at x 1600-1632.
* Mario's place on the screen is not fixed: each time he pushes against a pipe the camera lags and he ends 8 px or
  more further right (x - camera = 110 at the start, 118-120 after pipe 2, 124-128 after pipe 4 on the normal route,
  up to 147 on others). The network cannot see this. Precise jumps are therefore only possible on the normal route.
* The scenery also looks alike at other distances than 768 px (for example camera 1436 and 1692). I now list every
  pair of look-alike landmarks with different actions and give them the same action where it does no harm.

## Changes
Same construction (landmark = measured mean code of a 12-px piece of the level, voting "A" or "no A"), 151 landmarks
up to camera 1830, radii a little smaller (1.25 x local spacing, at most 2.4) so that look-alike places vote less.
Intervals with A held (camera coordinates):
* unchanged: 0-54, 142-224, 274-292, 314-352, 560-652, 762-822, 1204-1292; pipe 2: 466-506 (as in step 1);
  pit 1: 916-1028 (ends later only because its end looks like the start of the last interval).
* new 1374-1458: take-off at x 1498-1514 on the normal route: past the low brick, over goombas 7 and 8, landing on
  the brick row.
* new 1494-1580: starts exactly 120 px after the previous interval. Mario lands on the bricks about 110 px after
  take-off and decisions come every 12 px, so the first decision inside this interval is the first one after the
  landing. He jumps from the bricks (x 1618-1634) and should land on top of the high "?" block at x 1744-1760; from
  there he drops to the ground at about x 1860, behind the koopa and goombas 9/10, which pass underneath. (From the
  ground no jump can rise between x 1630 and x 1787 without hitting one of the low "?" blocks, so the ground route
  through this cluster is hopeless.)
* new 1679-1716: Mario is in the air there; same action as the look-alike interval 1374-1458.
* new 1765-1830: take-off at x ~1889-1905, just past the low brick at 1888-1904, over the next goomba pair.

## Checks
98.6 % of the 15,930 recorded pictures get the intended action, errors at interval edges only; leave-one-game-out
is the same where several games exist. Beyond camera 1530 there is one recorded game, so that part is unchecked.

## What I expect
The pipe section should again work in ~80 % of the games, and most of those should pass goombas 7/8 (the take-off
window is 14 px wide, so maybe two thirds). The jump onto the "?" block is the least certain piece. Expected score
1300-1600, best games beyond x 2000.
