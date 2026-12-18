# Step 1 - release A when Mario arrives at a blocking pipe, press it again once he stands there

## What I saw in the baseline (call 000, score 758.8)
* 18 of 30 games end at the two tall pipes (x = 722 and x = 898): Mario lands at the foot of the pipe, then
  either is killed there by a goomba, or jumps back to the left and stands at the left screen edge until the clock runs out.
* In the data, every time Mario stood at the foot of such a pipe and took ONE decision without A and then an A action,
  the network itself went on with "right+A+B" (action 4) all the way up and got over the pipe (7 times at x=722, once at x=898).
  So the climb is already known to the network. What is missing is the release of A: at the foot it chooses
  2, 5 or 9 (all contain A) for up to 100 decisions, so A is never pressed freshly and no jump starts; and 9 walks him away to the left.
* Only 71 of the 512 hidden units are alive, and they split into a "moving" set and a "blocked" set.
  Two units of the blocked set matter here:
  * unit 349 (call it s): on when Mario is low and close to the side of a tall pipe. It comes on 1-3 decisions
    BEFORE he reaches the wall (also while he is still falling along the pipe) and stays on at the foot.
  * unit 463 (call it d): on when Mario has been standing still on the ground. At the foot of a pipe it lags unit 349
    by 1-2 decisions: on arrival s = 13..25 and d = 0..5, two decisions later d = 15..25.
    At the foot of pipe 3 d/s settles at 0.86..0.98, at pipes 2 and 4 above 1.0.

## The edit (5 numbers of 9.weight, nothing else)
    9.weight[1, 349] += 0.25      right
    9.weight[3, 349] += 0.25      right+B
    9.weight[4, 349] += 0.25      right+A+B
    9.weight[2, 349] += 0.25 - 0.45*0.93 = -0.1685     right+A
    9.weight[2, 463] += 0.45      right+A

Meaning, in Q differences:
* all four "right" actions gain 0.25*s against the other eight, so in the blocked state Mario no longer picks
  left+A+B / A / up (the retreat to the left that ends in the time-out);
* Q[right] - Q[right+A] changes by 0.45*(0.93*s - d): positive while he arrives (s high, d still low) -> he takes a
  no-A action = releases A; negative once he stands at the foot (d caught up) -> right+A = a fresh press = the jump starts;
* actions 1, 3 and 4 get the same amount, so the network's own choice between "keep holding the jump" (4) and
  "let go" (1, 3) is untouched. This matters: in baseline game 20 Mario rises past the corner of the pipe with
  Q[4] only 0.9 above Q[3]; pushing 3 alone would cut such jumps.
* I put the d term on action 2 only (not as a penalty on 1/3/4), because unit 463 also fires alone in a few other
  places (x about 290, 420, 1220, 1690); there the only possible side effect is "some action -> right+A".

## Check without playing (recomputing argmax on the recorded baseline states)
* arrivals at x=722 / 898: recorded "4 4 4 9 2 9 9 9" becomes "4 4 4 3 1 1 2 ..", i.e. release, then right+A, in all 9 cases I looked at.
* standing at the foot of pipe 3 (game 5, 29 decisions; game 24, 79 decisions): mostly 2 with a no-A action mixed in
  every 4-15 decisions (the unit values wobble with Mario's walking animation), so a missed release is repaired there too.
* the recorded climbs (4 4 4 4 ...) and the two recorded flights over pipe 3 (games 9, 20) keep action 4.
* in normal running states (mean Q > 20) the choice changes in 3% of the decisions, never from a right action to a non-right one.

## What I expect
Far fewer time-outs at x = 722 / 898 and fewer deaths at the foot of the pipes; more games reaching x > 900.
Mean score well above 758.8 (my guess 900-1050). Risks: the 25 recorded running states where "A alone" turns into a
no-A right action just before pipe 2 (a jump may be cut short there), and the foot of pipe 2/4 where d/s > 0.93 so no
extra release happens after a missed one (only the 5% random actions help there).
