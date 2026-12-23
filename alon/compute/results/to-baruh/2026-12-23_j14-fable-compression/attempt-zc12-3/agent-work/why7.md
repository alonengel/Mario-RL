# Step 7 — the step-3 network, untouched up to camera 2125, plus one addition on staircase 2

## What step 6 showed (score 1377.0; step 3 is still the best with 1420.7)
* The early part behaved exactly as in step 3, as intended. Losses came from my two small "improvements":
  - moving the jump over goombas 7/8 4 px later cost two games (they met the goomba, x 1524-1528);
  - ending the pipe-2 interval one piece earlier released A during the climb in one game (camera stuck at 489.5).
* Staircase 1: every game ended in its gap (x 2226). There the network alternated A / no A from one decision to the
  next (the gap's screen is exactly on the border between "release before landing behind pipe 2" and "press"), which
  gives one-decision hops, too low for the 64-px wall. Three games escaped after a long time, three stood there until
  the time limit. In step 3, where this region had no landmarks of its own, 4 of 6 games got out.
* Tests on the recorded pictures of ideas I then dropped:
  - A "standing still at the foot of pipe 2" landmark (to replace the fragile press behind pipe 2 by a standing jump)
    is not reliable: the same standing screen differs by up to 0.5-0.7 between games (the goomba behind the pipe is at
    different places), which is as much as the difference between standing and still running (0.6).
  - Landmarks with a radius below ~1 cannot be built at all with my layer 1: the piecewise-linear |c|^2 has an error of
    +-0.4, larger than R^2.  (For this test I printed the result for radius 0.45 and 0.4; I did not use either.)
  - Any landmark on staircase 1 or in its gap, even with 0.3 of the normal vote and the same action as its look-alike
    in the pipe section, changes 8-23 decisions at the press behind pipe 2 (camera 554-560) on the recorded pictures.
    That press decides whole games, so I leave staircase 1 without landmarks, as in step 3.

## The network
* Camera 0..1830: the landmarks, radii and votes of step 3, unchanged.
* New: landmarks for camera 2240..2358 only (foot, steps and top of staircase 2) with 0.3 of the normal vote:
  "no A" up to 2307, "A" from 2307. In step 3 the fallback kept A held all the way up staircase 2, so on its top there
  was no new press and all four games that got there walked into the pit (x 2471-2473). Now Mario climbs the 16-px
  steps by random one-decision hops (as in step 6, where it worked) and the first A on the top is a new press.
  For three of those four recorded games the press falls on the top (x 2428-2440); for the fourth it comes too late.
* Check: on all 46,000 recorded pictures with camera < 2125 the new network takes the same decision as the network of
  step 3 (0 differences); it differs only between camera 2125 and 2360.

## What I expect
The 30 test games are fixed, so everything up to staircase 2 should repeat step 3 exactly (score 1420.7 if nothing
else changed). Three games should now cross the pit and reach about x 2760: about 1450.
