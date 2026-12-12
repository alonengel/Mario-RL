# Step 5 — pipes: longer and firmer "wait" (version 2); first Goomba: keep A pressed in the jump

Built on step 3 plus the two pipe units of step 4, of which unit 5 is rewritten; one new unit (row 7).
Scores so far: baseline 1149.2, step 1 1359.0, step 2 1349.9, step 3 1403.1, step 4 1356.1; one trial of the pipe
part of this step alone (call 005) gave 1319.3.

## Why I do not read much into the last two scores
Comparing step 3 and step 4 game by game shows that four games already differ at x 171-227, long before any pipe.
The only thing that changed there is that the two re-used "dead" hidden units lost their original contribution of
about +-0.005 to Q1-Q0 — enough to flip a decision where the network is undecided, and two of those four flips ended
in a death at the first Goomba and one in a survival. With 30 games a difference of +-50 points is this kind of
luck (in the trial, 4 games died at pit 2, every one of them after a random action; one of them was the game that
had reached the flag). So I judge the pipe units by what they were built to change:

| | step 3 | step 4 (v1) | trial (v2) |
|---|---|---|---|
| games standing stuck at a tall pipe for >= 7 decisions (pipes 2+3+4) | 26 | 21 | 12 |
| of these, not started by a random action | about 14 | 9 | 0 |
| passed the block / two Goombas behind pit 2 | 13 of 18 | 10 of 13 | 12 of 14 |
| passed the Koopa at x 1650 | 6 of 12 | 4 of 10 | 9 of 13 |
| died before x 900 | 8 | 10 | 9 |

## What step 4 and the trial showed about the pipes
- With v1 the stuck games fell into two groups: (a) a random jump press or a random release, (b) the network's own
  weak hop 91-104 px before pipe 3 and 4 (Q1-Q0 about +0.1 .. +0.8 there; the v1 wait zone only starts at 90 px),
  which leaves Mario in the air when the real jump signal comes; he then lands with A held and cannot jump.
- For the 4-tile pipes 3 and 4 the network's own take-off point (pipe 63-69 px ahead) is marginal even with a full
  hold: a walking jump rises only about 66 px, so Mario must reach the pipe wall while still rising. Take-off has
  to be at <= ~62 px (games 12 and 23 in step 4 took off at 66-72 px with a perfect hold and still failed).
- Version 2 fixes both: every one of the 12 stuck events left in the trial follows a random action.
- Fewer stops also means fewer games standing far right on the screen, where the network's own (screen-position
  based) jump signals come too late: that is the reason for the better pass rates at the block and at the Koopa.

## The edit
1. **Unit 5 "WP" (rewritten): `ReLU(30*c60[5,6] + 3*c7[5,6])`, output weight -1 on Q1.**
   c7[5,6] is on when the left edge of a tall pipe is 91-118 px ahead, c60[5,6] at 62-90 px. Q1-Q0 gets about
   -3 at 91-118 px (cancels the weak hop) and -10 .. -25 at 63-90 px for pipes 3 and 4, so their take-off moves to
   56-62 px; for pipe 2 (3 tiles) c60[5,6] is already 0 at 63-69 px and the take-off stays there.
   Outside the pipes it fires on about 0.5 % of the frames: at x 300-350 and near the stair-cases (x > 2050). In the
   trial that released A once while a game stood stuck against the second stair-case (it got free after 7
   decisions instead of the usual 40-120); I saw no case where it kept Mario from climbing.
2. **Unit 6 "TP" (unchanged from step 4):** hold A while the pipe edge is 28-62 px ahead.
3. **Unit 7 "TG = first Goomba: keep A pressed" (new): `ReLU(10*c19[5,0])`, output weight +0.7 on Q1.**
   Three games (10 %) die at the first Goomba in every call (x 293-298). The network waits correctly
   (Q1-Q0 = -5 .. -20 up to x 245) and jumps correctly at x 248-256 (+0.4 .. +5), but for the next decisions it is
   undecided (-0.8 .. +0.5), and when it lets go after one decision the hop is too short and Mario lands in front of
   the Goomba. c19[5,0] is silent in the whole level except in three places: x 255-275 (0.2-0.4), behind pit 1
   (x 1210-1259) and behind pit 2 (x 1500-1539); it is never on while Mario is stuck. With weight 7 it adds +1.2 ..
   +2.3 at x 258-272. On the step-3 frames this turns the fatal releases of the three dead games into holds
   (game 13: -0.5/-0.5/-0.3 -> +0.1/+1.1/+1.4; game 17: +0.1/-0.8 -> +1.3/+1.8; game 26: -0.3/+0.1 -> +1.9/+1.8).
   Side effects: behind pit 1 Mario will jump under the brick row at x 1232-1280 (he bumps it from below; the
   take-offs that hit the bricks from the side happen earlier, at x < 1200, and are not touched); behind pit 2 it
   only supports the hold of the jump over the two Goombas.

## What I expect
- First Goomba: 0-1 deaths instead of 3 (about +50 on the score if nothing else changed).
- Pipes, block and Koopa as in the trial (stuck events about 12, all after random actions).
- The total will again move by luck; my estimate for these 30 games is 1400-1500.
