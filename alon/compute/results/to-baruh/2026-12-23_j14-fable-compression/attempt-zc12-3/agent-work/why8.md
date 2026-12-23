# Step 8 — two additions behind camera 2240; everything before is the network of step 7

## What step 7 showed (score 1430.2, the best so far)
* As planned, the 30 fixed games repeated step 3 exactly up to staircase 2. There only one of the four games crossed
  the pit (x 2760); the other three got the new press too late (x 2449-2461, already past the edge of the top at
  x ~2444) and fell in.
* The reason is Mario's place on the screen. After climbing the 16-px steps by random hops (each hop pushes against a
  step, and the camera lags after every push) he stands 133 to 155 px right of the camera, not ~125 px as I had
  assumed. The recorded camera positions when he stands on the third step (x 2402) are 2248-2280, and the top
  (x 2404-2442) is 6 to 38 px later.
* The games that cross the pit all end the same way: after pipe 5 the fallback presses A at x ~2670-2690, under the
  low block row (x 2688-2752); Mario bumps his head, comes down at x ~2730 holding A and runs into the last two
  goombas (x ~2760). They are still 40-50 px away at x 2740, so a jump that starts just past the row (x 2731-2750,
  far enough that his head no longer reaches the row) should clear both.
* Ideas tested on the recorded pictures and dropped: landmarks for the gap of staircase 1 (even at 0.3 vote they move
  the press behind pipe 2, and with that vote the gap still alternates A / no A).

## Changes (171 landmarks)
* Camera 0..2240: unchanged. On all recorded pictures (40,252 with camera < 2240, including the 5,064 of step 7's own
  games) the new network takes exactly the decisions of the step-7 network.
* Staircase 2 (camera 2240-2358, vote 0.3): "no A" up to 2285, "A" from 2285 (was 2307). On the recorded climbs the
  first A now falls at x 2419, 2430, 2428 and 2438 for the four games, all on the top, and the stop on the third
  step (camera <= 2280) keeps "no A".
* New landmarks for camera 2500-2622 (vote 0.3): "no A" up to 2594, "A" from 2594. On the six recorded passes the
  first A falls at x 2729-2753.

## What I expect
The same score as step 7 for the 26 games that end before staircase 2. Of the four that reach it, two or three should
now cross the pit (x ~2760 instead of ~2470), and those that cross have a chance at the last goombas; behind them are
pipe 6 and the final staircase, where the fallback holds A and random releases make Mario jump. About 1450-1480; a
finished level is possible but not likely.
