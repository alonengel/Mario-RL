# Step 9 — no hop on landing from pipe 4 (the first pit)

## What step 8 showed (call 010, score 970.3)
Step 8 scored what its trial had scored. Eight of the sixteen games that got past pipe 4 died in the first pit
(x ~1125). In step 8 I called the four extra pit deaths chance. Looking at all sixteen with the height tracker
shows that the pit deaths themselves are not chance at all:

| what Mario does after pipe 4 | games (step-8 trace) | result |
|---|---|---|
| lands at x ~995, runs (R+B) to x 1017-1031, then jumps and holds A 5-6 decisions | 1, 19, 22, 24, 25, 27 | all pass |
| lands at x 975-990 and presses R+A+B at once (x 977-990); the network itself lets go one decision later (R+B wins by 3-4); he is in the air again at x 1012-1030 when the real pit jump is asked for, the press is wasted, he lands at x ~1046 with A held, cannot jump, brakes and walks into the pit | 2, 3, 10, 13, 18, 23, 26 | all die |
| same early hop, but a random action releases A at the right moment | 9, 28 | pass |

The early press is weak: A is preferred by only +0.1 to +1.3 in five of these games (2, 3, 9, 10, 23) and by
+2.0 to +4.2 in four slower ones (13, 18, 26, 28).

## A handle on "just landed from pipe 4"
Units 305, 227 and 230 are all high together in only two stretches of the level. Their sum S3 is 80-100 at
x 950-995 (in the air before the landing, and on the ground in the fast games; 86-88 at the five weak early
presses), 41-85 at x 995-1010, about 35-50 where the real jump is made (x 1017-1031), 55-96 around x 780-820
(after pipe 3), and below 79 everywhere else (largest value in the opening: 78.7).

## The edit (on top of step 8)
One spare hidden unit (99): `7.weight row = row305 + row227 + row230`, `7.bias = their biases - 79`, so it
computes relu(S3 - 79). Its `9.weight` column is -1 for the five actions that hold A. At the five weak early
presses that is -7 to -9 against +0.1 to +1.3.

## Offline check on the recorded step-8 states
71 of 3,217 choices change: 42 at x 940-990 (the five early presses become R+B; A presses in the air before the
landing become up / L / noop, which costs nothing), 29 at x 762-813 (A released during the descent from pipe 3;
six R+A+B presses near the goombas there become noop or R+B — a side effect I could not judge in advance),
none in the opening.

## What the trial of exactly this network showed (call 011, a `score` call: 1063.1)
- First pit: 13 of 16 games pass (step 8: 8 of 16). Twelve of them now do exactly the first row of the table:
  on the ground to x 1006-1026, then one held jump. The three deaths: episode 13 (the slower kind of early hop,
  S3 = 54, which this unit does not reach — as expected), episodes 9 and 24 (a random action cut the jump).
- Between pipes 3 and 4, where the side effect is: one death (episode 5 at x 799), the same as in step 8.
- The games saved at the pit die later at new places: x ~1240 (3), the second pit (2), x ~1500 (3), x ~1660 (4).
  One game reached x 2474.

## What I expect from logging it
The same 1063.1.
