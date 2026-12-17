# Step 1: "when blocked by a pipe, go right" (9.weight, 5 hidden units x 4 actions)

## What I saw in the baseline (call 000, score 758.8)
- 12 of 30 games end at x = 680-723 (in front of the tall pipe 3), 6 more at x = 800-900 (pipe 4);
  5 games hit the 2000-decision limit.
- In those places every Q value collapses to about 0 (normal running: Q is about 90-110). Over 10 700 of the 13 100
  recorded decisions are in such "blocked" states.
- In the blocked states the network picks left+A+B, A, up or right+A. The time-limit games are all the same trap:
  Mario turns left at pipe 3 (or pipe 4), walks back to the left edge of the screen (on top of pipe 2 at x = 612, or at x = 812),
  and then jumps in place / to the left (A, LAB, up) for 1800+ decisions. He never presses right again.
- At pipe 3, the deaths (x = 719-723) come right after the network picks left+A+B or A while rising against the pipe wall,
  so Mario does not move over the pipe top; a Goomba then catches him.
- Only about 12 hidden units are active in blocked states. Five of them (322, 349, 432, 379, 367) are almost
  silent in normal running (mean activation 0.07-0.8) and strongly active whenever Mario is blocked in the pipe area
  (sum S = 50-70). Their W9 columns are negative for every action (they predict "no progress"), and most negative for
  the right-moving actions (for example unit 349: RAB -1.31, RB -0.43, but LAB -0.01). So they are the units
  that push Mario to the left / to jump in place when he is blocked.
- Standing against a pipe, a jump only starts if A is released for one decision first. The network
  mostly holds A there (right+A again and again), so it waits for a random action to release A.

## The edit
For each of the 5 blocked-state units h, add a bonus to W9[a, h] for the right-moving actions:
R +0.035, RA +0.030, RB +0.042, RAB +0.030 (20 weights changed, nothing else).
The bonus scales with the activation of these units, so it is about +1.6 to +2.7 in Q when Mario is blocked (S = 55-70),
about 0 in normal running (S is 0 almost everywhere outside the pipe area). The extra bonus for RB/R over RA (about 0.6-0.8 Q at S = 65)
is the size of the typical RA-over-RB margin when standing at pipe 3. RA and RB are then almost tied there, so the choice
flips with Mario's walking animation (the pictures change every decision while he pushes against the pipe). That gives
A-release then A-press, which is a new jump.

## Checked on the recorded states (no playing)
- Blocked states: left / in-place choices disappear. At the left-edge traps the choice becomes RB (run right).
  At pipe 3 standing: RA 69 / RB 75 / R 3 (was RA 118, LAB 25, ...).
- States with max Q >= 15 (normal play): 63 of 2337 decisions change (2.7%), all toward right-moving actions.

## What I expect
No more time-limit games in the pipe area, and fewer deaths at pipe 3. More games reach pipe 4 and the first pits
(x = 1100-1450), where new failures will show up. Score should rise from 758.8, maybe to 900-1100.
Risk: the RB bonus releases A in some mid-jump states near a pipe wall (about 35 of 190 decisions with max Q 5-15),
which can cut a jump short; Mario then has to jump again from standing.
