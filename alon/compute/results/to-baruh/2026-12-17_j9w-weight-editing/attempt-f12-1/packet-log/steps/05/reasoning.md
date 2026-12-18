# Step 5 - pipes: a wider window for "he has only just arrived, so let go of A"

Start: the step-4 network (score 980.4). One number changes: 9.weight[2, 349].

## What I measured
To see what really happens at the pipes I wrote a small tracker that finds Mario's sprite in the recorded pictures
(a 6x3 pixel template; row 67 = standing on the ground, the top of pipe 3 is row 45). With it, every first arrival at
x = 722 and x = 898 in call 003 could be read decision by decision.
The pipe logic of step 2 is: right+A gets +0.45*d - 0.45*c*s, with s = unit 349 ("low next to a tall pipe"),
d = unit 463 ("has been standing here") and c = 0.35. So A is released while d < 0.35*s and pressed after that.
* It works as designed when it fires: release in the air (rows 60-64), press on the ground (row 67), then rows
  64, 58, 54, 50, 47, 45 = over the pipe in 7-8 decisions (games 3, 18, 19, 28; game 6 at pipe 4).
* In 9 of the 17 arrivals at pipe 3 it did not fire and Mario then stood there holding A for 20-204 decisions,
  waiting for a random action to release it. In most of these d was already 5-8 on the arrival decision while
  s was 19-22, i.e. d/s = 0.26-0.42 - just above the 0.35 threshold (games 4, 6, 9, 11, 21, 27).
* The other side of the window: standing at the foot d/s is 0.62 or more in every recorded case, and in a rise that
  started from the ground it is 0.6-1.1 (lowest two cases 0.44 and 0.47).
So the gap between "arriving" (up to 0.42) and "standing / rising" (0.6 and more) is real, and 0.35 sat inside
the arriving group. 0.45 sits in the gap, just under the lowest recorded rise.

## The edit
    9.weight[2, 349]:  base - 0.45*0.35  ->  base - 0.45*0.45     (-0.3291 -> -0.3741)
Nothing else changes.

## Check without playing (edited network run with forward() on the recorded pictures of call 003)
New releases on the arrival decision: game 4 (x=722, row 64), 6 (724, row 63), 9 (720, row 65), 10 (722, row 60),
and at the foot of pipe 2 games 1, 10, 11 (row 67). The recorded rises keep an A action (some change from
right+A to right+A+B, which is the same for the jump). 24 of 5484 recorded decisions change outside game 21's
long stay at pipe 4, none from an A action to a no-A action during a rise.
Known weak spot, unchanged: game 21 at pipe 4 has d/s = 0.65 while standing and the base network prefers no-A there,
so it still never completes a jump (time-out).

## Result of the trial run (call 005, same network, not a step)
1068.3. Decisions spent at the pipe-3 wall: 627 -> 385 in total (game 11: 204 -> 10, game 9: 31 -> 6, game 4: 20 -> 6).
Games 1, 4, 5, 9, 11 end much further (1433, 1521, 1262, 1798, 1668), games 6 and 10 end earlier (1426, 709).
This step logs that network; the score must repeat exactly.
