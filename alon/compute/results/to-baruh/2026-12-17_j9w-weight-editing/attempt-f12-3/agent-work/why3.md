# Step 3 — at a pipe, let go of the jump button for a moment so that the next press starts a jump

## What step 2 showed (call 002, score 771.4; step 1: 782.0; baseline 758.8 — all within the noise of 30 games)
- As predicted, Mario now holds R+A at every pipe, and the waits fell from hundreds of decisions to tens:
  pipe 3: 20, 26, 28, 28, 40, 42, 51 decisions; pipe 4: 37, 42, 44; pipe 2: 13, 19, 31.
  Every wait ended the way I expected: a random action without A, then R+A started a jump that was held to the
  top and cleared the pipe (no more jumps cut by the network itself).
- But the wait is still dangerous: episodes 17 and 26 were killed by goombas while standing at pipe 4, and
  5, 13, 19, 24 at the foot of pipe 3.
- The cause of the wait: Mario arrives with A already held, and a jump needs A released and pressed again.
  While he stands there the picture hardly changes, so a network without memory keeps giving the same answer.

## The mechanism I use
While Mario pushes against a pipe his walking animation still runs. The "no scroll" level
s = h349 + h322 follows it: on the ground it swings over 5-10 units with a period of 3-5 decisions
(e.g. 44 44 43 47 44 44 49 48 44 ...). In the air during the jump s is much lower. Measured in the step-2 trace:

| place | s on the ground (holding R+A) | s in the air during the jump |
|---|---|---|
| pipe 3, seven visits | 41-49, 42-51, 43-49, 43-49, 41-48, 45-54, 49-62 | 28-39 |
| pipe 4, three visits | 35-47, 42-58, 49-59 | 21-28 |
| pipe 2 | 38-42 | 14-24 |

So "s inside a narrow band that the ground swing crosses, but that the air never reaches" is a state the network
can see that means "standing at an obstacle, this phase of the animation". Releasing A only inside such a band
gives release -> press -> jump within one animation cycle, and never releases during the rise.

## The edit (on top of step 2)
Eight hidden units that never fire (3, 413, 344, 255, 475, 158, 353, 360; still at their initial weights) become
threshold units on s: each gets `7.weight row = row349 + row322`, `7.bias = bias349 + bias322 - t`, so it computes
relu(s - t), for t = 42, 43, 44.5, 45.5 and 50, 51, 53, 54. Their `9.weight` columns are zero except for the
five actions that hold A (R+A, R+A+B, A, L+A, L+A+B), with values -8, +8, +8, -8 per band. The sum is a trapezoid:
Q of every A action drops by 8 while s is in [43, 44.5] or [51, 53], with 1-wide ramps, and is unchanged
elsewhere (exactly 0 change for s < 42). 8 is more than the lead of R+A over R in these states (1.2-3.5).

## Offline check on the recorded step-2 states
- s in [43, 44.5] and [51, 53]: the choice changes from R+A to R in 87 of 87 states; on the ramps in about half.
- s < 42 (all running, all in-air states at pipes): Q is bit-for-bit the same; 132 of 2,714 choices change in total.

## What I expect
- At pipes 3 and 4 the wait drops from ~35 decisions to a few (the first time the swing enters and leaves a band).
  Ten of the eleven visits measured above cross a band; pipe 2 (s 38-42) does not and keeps the step-2 behaviour.
- Fewer deaths while standing at pipe 4 (2 in step 2). The four deaths at the foot of pipe 3 happen 5-6 decisions
  after arrival, when s has only just reached 42-46, so I expect to save at most one or two of them.
- Deaths in normal running (first goomba 7, goomba between pipes 2 and 3) are untouched.
- Score: +20 to +50 expected, again inside the noise; the trace (waiting time per pipe visit) is the real test.
