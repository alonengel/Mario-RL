# Step 4 — wait one decision before the enemy jump at the lone low brick

Step 3 scored 2479.2 (16/30 flags). The landing rule did what was meant: at the 4-Goomba group 18 of 21 games
passed (11 of 22 before); the three that did not were all hit by a random action there (release at the 2nd decision,
a forced jump 84 px before the group, a forced press in the very decision of the landing).

Lost games in call 002: 4 at the Goomba pair under the lone brick (x 1525-1531), and 10 with a random action at
a bad moment (3 at the group, 2 forced jumps under the last bricks in front of a pair, 2 at the 3-wide pit, 3 others).
The brick pair is the only loss left that is not started by a random action, so this step is about it.

## What happens at the brick (calls 001 and 002, work/pair.py)
The brick is one cell, 3 rows above the ground, at x 1504-1520. The pair's first Goomba comes within 2 columns
when it crosses a cell border at x 1536; Mario is then somewhere in x 1481-1496 (his phase is random), so the
distance is 1527 - x = 31..46 px. A jump from x <= 1493 bumps the brick, lasts only 5 decisions and lands
about 47 px nearer to the Goombas:
- take-off x 1484-1488 (distance 39-43): Mario comes down on the first Goomba — 9 of 9 lived;
- take-off x 1490-1492 (distance 35-37): he is past the first and comes down just in front of the second
  (the 23 px between them) — 4 of 5 died;
- take-off x 1493-1494 (33-34): he comes down on the second — 3 of 3 lived;
- take-off x 1495-1501: he is far enough right not to bump, the jump is longer and he lands behind the second —
  6 of 6 lived.
So one phase of 3-4 px out of 16 is deadly, and one decision later (7 px further, 9 px nearer) it is safe.

## E. The hidden units `wait{x}_{x2}_{x1}` (x, x2, x1 = Mario's column in frames 3, 2, 1; each within 1 of x)

    ReLU( Mg(10,x)                       Mario stands on the ground now
        + S3(7,x+1) + S2(7,x2+1)         a block 3 rows up is one column ahead now and in frame 2 ...
        + S1(7,x1+2)                     ... and was two columns ahead in frame 1 (he entered this column one decision
                                           ago: he is 7-14 px into it = take-off x 1487-1494 at the brick)
        + E3(10,x+2) + E3(10,x+4)        Goomba pair exactly 2 and 4 columns ahead
        + M2f(10,x2) + M1f(10,x1) + STAB he was on this row in frames 1 and 2 (walking, not just landed)
        - 8
        - 5 [ S3(7,x)                    a block right above him: other situation
            + E3(10,x+1) + E3(10,x+3)    an enemy next to him, or the pair is closer together
            + E2(10,x2+1) + E2(10,x2+2) ] )   the Goomba was already within 2 columns in frame 2 (no second wait)

output weight -1 on Q1: the unit is 1 when all nine conditions hold and cancels a jump unit of exactly 1 (the enemy
trigger alone); with any other reason to jump (wall, drop, rising) the jump still happens. One decision later frame 2
contains the Goomba 2 ahead, the unit is 0 and Mario jumps from x 1494-1501 with 24-31 px to the first Goomba.
New conv1: Mg (feet with solid below), S2, S1 (solid of frames 2, 1), M1f (feet of frame 1), STAB (Mario in the same
row in frames 1 and 2); conv3 passes them at full resolution on the rows needed.

Check on the recorded maps of call 002: the new network differs from step 3 in 7 of 11539 decisions, all at the
brick, take-off x 1488-1493: the four games that died there, the one that lived at x 1492, and two that lived at
x 1488 and 1493 (they move to x 1495 and 1500, where 6 of 6 lived). It does not fire at the other low blocks (there
the pair reaches 2 columns in another phase or Mario is under the blocks), nor anywhere else.

## Expectation
The 4 games lost at the brick should pass it (3 or 4 of them), and about three quarters of those reach the flag:
18-19 flags, score about 2600-2700. Risk: the later take-off has 24-31 px to the first Goomba, less than the
usual 31-46; and three games that lived are moved to another take-off.
