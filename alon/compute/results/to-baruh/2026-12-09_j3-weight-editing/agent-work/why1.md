# Step 1 - a hand-built "pit controller" on two unused hidden units

## What the baseline does wrong (call 000, score 1149.2, 0/30 finish)
Where the 30 games end:

| place | games | what happens |
|---|---|---|
| first pit (x 1104-1136) | 12 | falls in |
| two Goombas after the second pit (x ~1500) | 6 | walks into them |
| Goomba between pipes 2/3 and 3/4 (x 660-840) | 6 | 5 of them after being stuck at a pipe |
| second pit (x 1376-1424) | 2 | a random "release" in mid-jump |
| first Goomba (x ~298) | 2 | |
| Goombas at x ~2020 | 2 | |

22 games reach the first pit and 12 die there, so this is the largest single loss.

Looking at the pictures of the 22 approaches:
* A full jump (A held ~8 decisions) carries Mario 84 px; a 4-decision hold 70 px; a 1-decision hop 42 px.
  The pit is 32 px wide, so a full jump only clears it when Mario takes off at x >= ~1042
  (62 px before the edge). Episode 1 took off at 1039 and hit the far wall; episode 24 took off at 1042 and just made it.
* On the ground, 70-90 px before the edge, the network's Q1-Q0 hovers around zero (-0.5 .. +0.5), so in
  about half of the games Mario takes off at x 1026-1039: too early (episodes 1, 2, 7, 10, 11, 14, 18, 27).
* In other games (0, 9) he takes off at 1046-1054 but releases A after 4 decisions (hidden unit 489, a
  "you are about to fall in" unit with output weights -0.86 / -1.69, pushes Q1 below Q0 in mid-air) and drops in.
* At the second, wider pit (48 px) the baseline timing is right (take-off 43-47 px before the edge), but there
  a full 8-decision hold is needed and one random release (5 % per decision) kills: that is how episodes 4 and 24 died.

So the rule I want near any pit: **do not take off while the edge is still far; take off when it is
within ~40 px; then keep A held until Mario is over the pit.** Taking off late also needs a shorter hold,
so random releases hurt less.

## What in the network can carry this rule
I computed the frozen conv features (input of Linear 7) for all recorded decisions and looked for features
that depend on the distance D to the pit edge. Channel 43 on the bottom row of the 7x7 map is a clean,
translation-covariant "left edge of a gap in the floor" detector (receptive field = lower 36 rows of the
picture, 36 columns wide, stride 8 columns = 24 screen px):

| feature | active when the edge is (screen px ahead of Mario) | fires anywhere else in 5001 other decisions |
|---|---|---|
| (43, row 6, col 6) = 2155 | 68 .. 89 | never |
| (43, row 6, col 5) = 2154 | 40 .. 61 | never |
| (43, row 6, col 4) = 2153 | 19 .. 40 | 3 times, max 0.18 |
| (43, row 6, col 3) = 2152 | -9 .. 12 (edge under Mario) | 10 times, max 0.35 |

They behave the same at both pits (values 0.3-0.8 when on) and do not depend on Mario's height.
Feature (19, row 5, col 6) = 972 is on from ~40 px before the edge until Mario is over the pit
(elsewhere max 0.16, only at the very start of the level).
The distances are measured on the screen; Mario's own column on the screen varies by about +-8 px near
the pits, which the rule tolerates.

340 of the 512 hidden units never fire (pre-activation always < 0, weights still at their small random
initial size, output weights ~0.03). Two of them are reused, so nothing the network already does is touched.

## The edit
* **Unit 59 = WAIT.** Row of 7.weight cleared; weight 1 on features 2155 and 2154; bias 0.
  9.weight[:, 59] = (+5, -5), so Q1-Q0 -= 10 * (f2155 + f2154).  Active for D = 89..40: -3 .. -8.
  The baseline's Q1-Q0 on the ground in that zone is at most about +2.6, so Mario stays on the ground
  (and releases A if a random action made him hop).
* **Unit 76 = GO.** Row cleared; weight 1 on 2153, 2152 and 972; bias -0.2.
  9.weight[:, 76] = (-4, +4), so Q1-Q0 += 8 * ReLU(f2153 + f2152 + f972 - 0.2).  Active for D = 40..-9:
  +2 .. +10, more than the -1 .. -4 dips of unit 489, so the jump starts at D ~ 33-40 and A stays down
  until Mario is above the pit.

Only these two units change: 2 rows of 7.weight, 2 entries of 7.bias, 2 columns of 9.weight.

## Offline check (no game)
Rebuilding the inputs of the 5714 recorded baseline decisions and applying the edited layers: the greedy
action changes in 122 decisions, all at x 1010-1110 and 1290-1390 (the two pit approaches) - nowhere else.
In the recorded approaches the new Q1-Q0 is -4 .. -8 up to ~47 px before the edge and +4 .. +15 from
~40 px on, for normal and for right-shifted Mario positions.

## What I expect
* Most of the 12 first-pit deaths disappear; those games then meet the second pit and the Goombas at
  x ~1500, where the baseline loses 8 of 10. So I expect roughly 8-10 more games to end around 1420-1520
  instead of 1130: score about +100 to +180 (baseline 1149), still no finished level.
* The second pit should also get safer (later take-off, hold enforced by GO).
* Known remaining risk: a random jump 47-75 px before an edge gives a short hop that lands inside the GO
  zone with A still held (no new jump possible): a few % of approaches.
* The three later pits/stair gaps should trigger the same units (they key on the gap, not on the place).
