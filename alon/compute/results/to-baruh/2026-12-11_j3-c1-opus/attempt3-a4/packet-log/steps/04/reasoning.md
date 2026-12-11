# Step 4: "wait" before the goomba pair under the floating ? block (x ~1430-1475), on top of step 3

## What step 3 showed (call 004, score 1374.87)
Pits are mostly solved; 11 of 30 games now die at x ~1500, where two goombas walk toward Mario under a
floating ? block (level x ~1507). Comparing every game that reached this stretch:
- All passing games (ep 1, 5, 10, 15, 21) walk with A released from ~1424 to ~1477 (dQ -0.1..-0.9) and take off
  at x 1478-1484 (goomba at picture col ~57-59). Mario bumps the ? block from below and comes down on the goombas.
- The failing games (ep 0 passed by luck, 6, 7, 9, 11, 16, 18, 20, 23, 27) press A at x ~1442-1453 (or keep A held
  after landing from pit 2). That jump peaks at block height right as Mario reaches the block: he hits its side
  (x stalls at 1490), drops in front of the goombas and dies; or he is still in the air / holding A when he needs
  to jump (ep 3 pattern).
So the fix is: no press in the approach, then let the network take off at its usual point.

## What in the network marks this stretch
There is no clean goomba-distance feature (goombas are ~5 picture pixels; every candidate either moved by 0.01-0.07
or was a landmark). But conv channel 25 in grid row 3 is a landmark ruler for this stretch: cell (3,2) at
x ~1425-1455, (3,1) at x ~1445-1480, (3,0) at x ~1475-1510 (typical camera). Cells (3,1)/(3,0) are ~0 everywhere
else in the level. The ruler is in screen coordinates, like the goombas' spawn timing, so it shifts with the camera
offset together with the goombas (games with the camera 14 px further left take off ~1490-1495 and also passed).

## The edit
Hidden unit 418 never fires in the baseline (max pre-activation -0.04, weight row norm 0.59). Reused as "wait":
- `7.weight[418] = 0` except +4 on c25(3,2), +4 on c25(3,1), -4 on c25(3,0) (ends the wait when the landmark
  reaches the take-off cell), and -4 on c58(1,0) and -4 on c3(1,0): two features that are never active at
  x 1425-1475 but are active at the look-alike stretch x ~2000-2070 (brick rows, ? block, goombas), where the
  unit would otherwise fire a little. The vetoes can only switch the unit off.
- `7.bias[418] = -1.2`; `9.weight[0,418] = +1.0`, `9.weight[1,418] = -1.0` (adds -2.0 * h to Q1-Q0).
On the recorded decisions h is ~0.9-1.4 at x 1429-1463, ~0.5 at 1464-1477, ~0.1 at 1478-1484, 0 after;
it fires on 9 of ~24000 recorded decisions elsewhere (max 0.89).

## Expected effect
Offline on the step 3 trace: 34 flips, all press -> no press, all at x 1425-1480; the first change in each game is
exactly the early press of the 10 games listed above. The five passing games are untouched. Those 10 games should
now reach x ~1477 on the ground with A released and take off where the passing games do. If most of them pass,
each gains several hundred px (next killers are around x ~2000). Expected +60 to +150 over 1374.87. Risk: ep 0
used to pass by luck and now takes the standard route; the take-off itself is left to the network.
