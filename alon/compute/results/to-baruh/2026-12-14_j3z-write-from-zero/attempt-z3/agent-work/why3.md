# Step 3 — do not land right in front of the next enemy; second release for stair hops

Step 2 scored 2203.9 (8/30 flags). Its trace (call 001): the stairs repair worked (8 of the 9 games that reached the
second stairs passed), the forced jumps before the 3-wide pit no longer kill (cut, land before the pit, normal pit
jump). Lost games now: 11 at the 4-Goomba group (x 2003-2013), 3 at the Goomba pair under the brick at x 1530,
2 at the 3-wide pit, 2 at x 2750 (forced jump under bricks in front of a pair), 1 at the stairs pit (x 2470), 3 others.

## What happens at the 4-Goomba group (measured in call 001, work/group.py)
Positions of the Goombas can be read to about 2 px from the decisions at which they change map column. At
Mario's take-off (first Goomba G1 two columns ahead, 25-46 px) the others are at G2 = G1 + 23 px and
G3 = G1 + 80..91 px, G4 = G3 + 23. A full jump is 12 decisions = 84 px, Goombas walk 2.3 px per decision towards
Mario, so relative to them he lands 112 px ahead. Result: he comes down 5-25 px in front of G3 whenever G3 was more than
about 118 px away at take-off (all 9 such full jumps died), and on top of G3 when it was nearer (all 5 lived).
After a landing he needs one decision before he can jump again and a jump needs about 20 px, so everything from 5 to
about 30 px in front of an enemy is a deadly landing place.

A jump that is released lands k + 5 decisions after take-off when A was held k decisions; so *releasing now always
lands 5 decisions later*, where a Goomba that is now 47 px ahead will be. If Mario releases at the moment G3 comes
within 5 columns for the first time (it is then 78-96 px away) he lands 31-49 px in front of it — room for a normal
enemy jump — and G1, G2 (then 0-2 columns ahead) are already passing below him.

## D. The new hidden units `cute{x}_{x2}` (x = Mario's column 0..10, x2 = x-1, x, x+1 = his column in frame 2)

    ReLU( Mair(6,x) + Mair(7,x)                      Mario in the air on row 6 or 7 now
        + E3(10,x+5)                                 ground enemy exactly 5 columns ahead now
        + M2f(6,x2) + M2f(7,x2)                      Mario's feet on row 6 or 7 in frame 2, column x2
        + 0.5 E2(10,x2+6) + 0.5 E2(10,x2+7)          in frame 2 that enemy was 6 or 7 columns ahead of him
        - 3
        - 5 [ E2(10,x2+5)                            ... and none was 5 ahead then (so: first time within 5)
            + E3(10,x+3) + E3(10,x+4)                another enemy at the landing place
            + S3(10,x-1 .. x+5)                      a pipe or step under Mario or ahead: the jump is for that
            + PIT(12,x-2 .. x+5) ] )                 a pit below or ahead: never shorten a jump there

output weight -20 on Q1 (value 0.5 or 1 when it fires), so it overrides "rising -> hold".
Rows 6/7 in both frames = 4th..8th decision of a jump from ground level (rows of a jump: 9,8,7,7,6,6,6,6). At the
3rd decision (row 7 after row 8) nothing is cut: an enemy that enters the 5 columns that early is near enough for the
full jump to come down on it (that is how 4 games passed the group in step 2), and a release there would drop Mario on G2.
New conv1 channels are plain copies (E3, E2, S3 = one class of one frame; M2f = Mario's feet in frame 2; PIT = empty
cell of row 12), new conv3 channels pass them at full resolution (single taps).

Check on the recorded maps of call 001 (forward only): the unit fires in 14 games at the group, always at the 4th-7th
decision of the jump, and with the measured positions the predicted landing is 33-45 px in front of G3 with G2
21-31 px behind; besides that it fires in 4 games near the first Goomba (forced early jump, Goomba comes within 5
columns) and once after the 3-wide pit — all of the intended kind. It does not fire above the pipes (gate).

## C. Second release for the stair hop
The game lost at x 2470 in step 2: the hop from the 3rd step was released by the network at its first decision,
but a random action pressed A there, and at the second decision the old network held on (full jump into the pit).
New conv1 `CUTSTEP2` (weight -10 into the jump unit): Mario 2 rows above the cell he stood in two decisions ago
(frame 1: Mario there with the step next to him; frame 2: one row higher, same column), nothing solid beside or under
him, the step top 2 rows below-ahead -> release. On recorded maps this changes 98 decisions, all second decisions of
stair hops, where A no longer does anything unless the first release was overridden.

## Expectation
Of the 22 games that reach the group about 11 passed; with the cut I expect about 16-18, and most of them go on to
the flag (8 of 11 did). Expected score about 2450-2650, 12-15 flags. Risks: the landing in front of G3 leaves
24-36 px at the next take-off, which is on the short side; and games now arrive at later places with other timing.
