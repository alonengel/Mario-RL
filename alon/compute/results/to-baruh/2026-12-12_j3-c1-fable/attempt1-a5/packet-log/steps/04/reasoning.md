# Step 4 — one decision later at the low brick (x ~1480), calm zone a little earlier on pipe tops

Built on the step-3 network (score 1463.9; step 2: 1431.5; step 1: 1412.9; baseline 1149.2).

## What step 3 did (call 003)
* Unit 76 with the new landing input: the "pressed one decision before landing behind pipe 2" deaths are gone
  for episodes 13 and 23 (they now reach x 1504 and 1415). Episode 8 keeps A released as intended but lands
  right on the goomba's position (a random jump from the pipe top put it there); episode 18 has a random press.
* Unit 319 (stall breaker): stalls at the foot of pipes 3/4 are shorter where the unit reaches
  (ep 1: 104 -> 24 decisions, ep 14: 36 -> 12 and it no longer dies there, ep 28: 39 -> 25, ep 22: released after
  4 decisions and on top of the pipe 6 decisions later). The unit never fired while Mario was moving.

## Problem 1: the jump at the low brick is taken one decision too early by some games
After pit 2 Mario must jump at x ~1480–1488: the jump hits the low brick (x 1504, 4 blocks up) from below and
he drops onto the first goomba. If he leaves the ground at x 1477 he clips the brick's lower left corner,
loses his speed (x stays at 1496 for a decision) and comes down in front of the goomba.
The network presses as soon as Q1-Q0 turns positive; in episodes 3, 13 and 20 the decision points fall on
x 1470 / 1477 / 1484, Q1-Q0 at 1477 is +0.38 / +0.19 / +0.14, and all three die at x 1504 in every run so far.
Games whose decision points fall on 1478–1487 survive (ep 5: 1478, ep 1: 1487, ep 12: 1486 …), and when Mario
is still on the ground one decision later the network asks clearly for the jump (+1.8 at x 1486–1487).

The feature that separates "x <= 1480" from "x >= 1484": ch4[6,0] (bottom-left grid cell, a gap detector for
the near edge). It sees the last sliver of pit 2 at the left screen edge: 0.43–0.51 at x 1466–1476,
0.25–0.37 at x 1477–1480, exactly 0 from x ~1482 on. Elsewhere it fires only for 3–4 frames per game in the
same situation after pit 1 (x 1163–1190), for 1–2 frames on top of pipe 3 (x 740–756) and weakly at x 933–967.

Edit: unit 285 ("a pit is just behind Mario", built in step 2 from ch43[6,0], output -8 x activation)
gets a second input: ch4[6,0] with weight 0.5, i.e. about -1.0 … -2.0 on Q1-Q0 until x ~1480.
Offline on the step-3 frames: the press at 1477 becomes -0.64 / -0.84 / -0.89 in episodes 3 / 13 / 20, the
decision at 1484 is untouched; ep 5: 1478 -> stay, ep 21: 1481 -> stay; they jump one decision later (1485, 1488).

## Problem 2: weak presses on top of a tall pipe before the calm zone starts
Unit 76 ("tall pipe behind / under Mario") began to act only when Mario was ~9 px onto the pipe.
Added input ch60[5,2] (pipe left edge at picture columns ~28–39), weight 1.0, so that weak presses on the first
part of the pipe top (+0.1 … +0.3) are cancelled too. Offline this flips 70 decisions, all with Mario on / over a
pipe (x 440–460, 660–680, 740, 900–920), all weak; real reactions stay (median Q1-Q0 of the kept jumps: +4.7).

## What I expect
* Episodes 3, 13 and 20 pass the goomba pair at x ~1505 (they have died there in every run); maybe one of
  the games that so far jumped at 1478–1483 does slightly worse because it now jumps at 1485–1490.
* Score: roughly +20 … +60.
