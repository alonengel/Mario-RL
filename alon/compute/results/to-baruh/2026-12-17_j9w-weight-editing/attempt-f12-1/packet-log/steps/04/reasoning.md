# Step 4 - goomba reflex: also catch the steepest onsets (one bias changed)

Start: the step-3 network (score 952.9). One number changes: the bias of spare unit 3.

## What step 3 showed (call 003)
The reflex of step 3 did what the check without playing had predicted, game by game:
games 0, 7, 11, 16, 27 now jump the first goomba (they end at x = 674, 1524, 1122, 722, 825 instead of about 305),
games 8 and 29 still die there. So the mechanism "let go of A when the danger begins, then press" is right.

Game 8 is the case I had left out on purpose: there unit 122 ("goomba close") jumps from 2 straight to 24 on Mario's
first decision on the ground (he falls from the "?" block right in front of the goomba), and unit 3
("very close", h3 = ReLU(p122 - 23.5), which pushes right+A+B) was already on at 24 and cancelled the release.
Looking at all 6 recorded ground deaths, the first danger decision has p122 = 14, 15, 16, 21, 23, 24 and the decision
after it 16, 19, 23, 24, 29, 32. A press on the first one is always wasted (A is held), so "very close" should start
above the highest first value, not inside the range.

## The edit
    7.bias[3]: p122 - 23.5  ->  p122 - 26       (h3 = ReLU(p122 - 26))
Nothing else. The release (+4.5 on right+B while p122 > 14 and unit 132 has not collapsed) now also wins at p122 = 24-26.
The press one decision later does not depend on h3 in the slow cases: there the base network's own lead of the A
actions (6.8 and 7.1 in games 11 and 16) is larger than the +4.5, and in the fast cases unit 2 ("late") or h3 itself
(p122 = 29, 32) takes over.

## Check without playing (edited network run with forward() on the recorded pictures)
* call 003 (step-3 games): exactly 1 of 5484 recorded decisions changes: game 8, x = 275: right+A+B -> right+B (release);
  the next recorded state (x = 282, p122 = 24, unit 132 down to 2) gives right+A+B = the fresh press.
* call 000 (baseline pictures): all 6 ground deaths show "release, then press" (games 0, 7, 8, 11, 16, 27).

## Expectation
Game 8 passes the first goomba; every other game plays exactly as in call 003 until something else changes, so the
score should be 952.9 + (game 8's new end - 309)/30, i.e. about +15 to +40. If game 8 still dies at x about 305, the
release came too late there (he has only 2 decisions on the ground) and the reflex cannot help in that case.
