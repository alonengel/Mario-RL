# Step 7 — take the pit jump one decision later

Step 6 scored 2737.8 (22/30 flags). Two of the five targeted games now reach the flag (game 10: landing in front
of the Goomba group after a forced jump; game 14: landing on the last pixels before the 3-wide pit). Games 13 and
15 pressed at their bounce landing as intended but the Goomba was less than a jump away. Game 0 was lost early
(x 297, before 2753): a random press in the last decision of its fall made the new press at the landing useless
(A already held); the old waiting decision had released it by accident. That is a 2.5 % event per such landing,
against the roughly one third of close landings the immediate jump saves, so the rule stays.

Lost games in call 006: x 296/297 (games 7, 0: forced jump / forced press at the first Goomba), 1413 (game 5: pit
jump released by a random action at its 2nd decision), 1807 (game 9: bumped jump comes down between the two Goombas
under the question blocks), 2006-2013 (games 11, 13, 15: group, all after a random action), 2751 (game 25: forced jump
under the last bricks).

## What this step changes: the 3-wide pit (game 5)
Measured in step 1: a jump whose A is released after k decisions is 7 (k + 5) px long: 42, 49, 56, 63 px for
k = 1..4. The drop trigger T3 fires at the first observation with Mario's centre in the last ground column,
i.e. 0-7 px into it. From there the far side of the 3-wide pit is 53-60 px away, so a random release at the 1st
or 2nd decision of the jump always falls in, and at the 3rd for the first 4 px: about 2.6 decisions x 2.5 % = 6.4 %
of all games die here (game 5 is one). One decision later Mario is 7-14 px into the column and needs 46-53 px:
a release at the 1st decision still falls in, at the 2nd only for the first 4 px: 1.6 x 2.5 % = 3.9 %.
The price is a random "no jump" at the later take-off: Mario is then 14-21 px in, i.e. on the last 2 px, or
already with his centre over the pit while his back foot still stands (up to about 4 px past the edge).

- hidden `pwait{x}_{x2}` = ReLU(Mg(10,x) + PIT(12,x+1) + M2f(10,x2) + S2(11,x2+1) - 3), weight -1 on Q1: Mario
  stands on the ground with a pit below-ahead, and in frame 2 the column ahead of him still had ground, so he
  entered the last column during the last decision -> the drop trigger (jump unit = 1) is cancelled once. At the
  next decision frame 2 shows the pit ahead, the unit is off and he jumps. An enemy trigger at the same time still
  jumps (jump units 2).
- hidden `over{x}` = ReLU(Mair(10,x) + PIT(12,x) + S3(11,x-1) + STAB - 3), weight +10: Mario on the ground row
  with no solid under his cell, his own column is pit, ground right behind him, same row in frames 1 and 2 ->
  press. This is the last chance when the later take-off was removed by a random action; if he is already falling
  the press does nothing.
- Landings in the last column are unchanged (fast landing: `pitnow` jumps at once; other landings: next decision).
- The stair pit is unchanged (Mario stands on row 6 there; these units are tied to row 10).
No new conv channels (S2 and S3 on odd rows, Mair on even rows, M2f, PIT exist since steps 3-4).

## Check
Hand-made maps: work/test7.py (18 cases) and the earlier files. On the 12943 recorded decisions of call 006 the new
network differs in 52, all "1 -> 0" at the first observation in the last column before the 2-wide pit (27 games,
x 1081-1090) and before the 3-wide pit (25 games, x 1352-1360). Nothing else.

## Expectation
This is a small gain in the long run (about 2 games in 100), and it shifts every game by one decision at
x 1090, so from there on the 30 test games meet their random actions in other situations: the score of this step
is in effect a new draw of the same policy. Steps 3-6 reached 22 flags partly with luck (the 8 lost games all need a
random action at a bad moment; I estimate the real rate of this policy at 65-70 % flags, about 2600-2750). So I
expect anything between 2550 and 2850 here; if it is below step 6, step 6 stays the network that counts.
