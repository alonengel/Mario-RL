# Step 6: make the hold over pipe 2 decisive; let go of A just before landing

## What step 5 did (call 005, score 1946.87; step 4 1854.57; baseline 1496.37)
As predicted there is no time-limit game left (step 4: 5) and 9 games reach the flag (step 4: 3, baseline 4).
The valley is entered by 8 games and all leave it (42-351 decisions inside). One game died at the foot of
pipe 4 while waiting with A down - the side effect I had named. Where the 21 other games end:
first Goomba 4, x 684-698 4, x 1517 1, x 1783-1976 6, pit 3 5, pipe 4 1.

Per game lost, the early places cost most (a death at x 300 costs about 2860 points of that game, one in pit 3
about 700), so I look at the first three places. This step makes two small changes.

## (a) The 5th hold decision over pipe 2 is not safe yet
Step 3 showed that the jump over pipe 2 needs A in the decision in which Mario reaches row 5 (x 606-626):
with it he comes down on the Goomba behind the pipe or behind it, without it he lands in front of it
(20 deaths in step 3). In step 5 this decision is carried by units 46 and 118 with weight 0.6. I listed the 22
such decisions of call 005: the margin of the best A-action over the best other action is only +0.5 ... +0.8
in six of them, and -4.2 in episode 16 (unit 46 = 6.0, unit 118 = 0.3): there A was released and the game ended
at x 693. Over pipes 2 and 3 together 27 % of these decisions have a margin below +1.
Unit 46 is the cleaner of the two: on in 89 % of these decisions with activation 4.7-11.1, 5 % over the second
staircase (where the 5th decision must not get A), 0 above row 5 and practically 0 when Mario is not rising.

**Edit:** `W8[right+A, right+A+B, A][46]`: +1.5 instead of +0.6 (i.e. another +0.9).
Check on recorded states: the margin in row 5 over pipes 2 and 3 is now above +4.9 in 95 % of the cases (before:
-0.3), 4 % below +1 (before 27 %); A-rate of the 4th/5th rising decision at pipe 2: 1.00 / 1.00 (0.96 / 0.96).
Over the second staircase nothing changes (5th decision 0.21). Side effect: standing in high places A is
pressed in 45 % instead of 38 %.

## (b) A is pressed in the air just before landing
The commonest death near an enemy is still: A is pressed in the last one or two decisions of the fall, Mario
lands with A down, and the jump he needs on the ground cannot start (examples in call 005: episode 20 at x 284,
episode 15 at x 1925, episode 6 at x 1952; the same wasted press in front of the second staircase at x 2316
leaves him standing at its foot for 30-50 decisions). The network cannot see that A is down; the A-gates
(482, 257, ...) simply fire as soon as an enemy or wall is close, in the air as well as on the ground.
Unit 337 marks exactly these moments: it is on in 41 % of the decisions one or two before landing with an enemy
ahead and in 43 % of those with a wall within 3 cells, with activation 5-16, but in only 7 % / 6 % / 0 % of the
standing decisions with an enemy / a wall / a pit ahead, 0 % on the top of the second staircase, 7 % while
rising. (Units 218, 150, 475, 162 looked similar but are also on while standing in front of an enemy, on the
staircase top or in front of a wall, so I leave them alone.)

**Edit:** `W8[a, 337] -= 0.6` for the five A-actions.
Check: A-rate in the last decision before landing with an enemy ahead 0.21 -> 0.15, with a wall ahead
0.74 -> 0.68; in the three examples above the margin is +1.6, +1.1, +2.3 and unit 337 is 5.0, 10.0, 16.5, so
all three flip. Standing decisions are unchanged or slightly more often A (enemy within 2 cells 0.77 -> 0.81,
from change (a)). Cost: the second rising decision of the standing jump out of the valley drops from 0.99 to
0.87 (unit 337 is weakly on there), so leaving the valley takes a few more tries.

## What I expect
- (a): one or two fewer deaths at x 684-698 per 30 games, mainly a protection for games I have not seen.
- (b): a few fewer deaths at the Goombas (x 300, x 1783-1976) and fewer long waits at the foot of the stairs;
  the unit covers only about 4 in 10 of the wasted presses, so the effect is limited.
- Together perhaps +50 to +150; the noise of one call is of the same size, so I will check in the trace:
  margin and action at x 606-626, deaths at x 684-698, presses in the last air decision, time in the valley.
