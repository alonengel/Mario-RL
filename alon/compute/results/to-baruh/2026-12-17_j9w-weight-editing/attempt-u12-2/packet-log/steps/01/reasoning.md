# Step 1: when stuck at a tall pipe, push right and jump (new detector unit 177)

## What I saw (baseline, call 000: mean x 758.8)
- 18 of 30 games end at a pipe: 12 at pipe 3 (x 681-723) and 6 between pipe 3 and pipe 4 (x 800-899).
  Five of them hit the 2000-decision limit.
- In these games the hidden layer switches into a separate "stuck" regime. Units 349, 322, 367, 379 (plus 432, 137, 463)
  read the tall-pipe-in-the-middle-of-the-screen pattern. They are active in about 100% of states with max Q < 5 and in
  5-11% of normal states.
  - Their W9 weights pull every Q to about 0.
  - They are most negative on R+A+B. Unit 349: R+A+B -1.31, while the other actions are -0.01 to -0.43.
  - What is left is a near-tie (0.005-0.4) among L+A+B, A and up.
- The result: Mario stands at the pipe face pressing L+A+B / A / up, or walks back left. He then sits on top of pipe 2 at
  the left screen edge (x 611), or at the left edge at x 812 before pipe 4, until the time limit. Neither leaves can move
  him right.
- The baseline games that did get over pipe 3 or pipe 4 from a standstill (games 5, 17, 18, 24) all did it the same way:
  - They kept pressing right with A (R+A / R+A+B) at the pipe face.
  - A decision without A arrived (often a random one), which made a new A press possible.
  - The next R+A(+B) started a jump, A stayed held while rising, and Mario got over the 64 px pipe.

## The change
Unit 177 is never active in the baseline: its maximum pre-activation over all 13143 recorded states is -8.4, and its
row is untrained. I turn it into a thresholded copy of the stuck unit 349:
- `7.weight[177,:] = 7.weight[349,:]`
- `7.bias[177] = 7.bias[349] - 9`, so h177 = relu(z349 - 9)
- `9.weight[:,177] = 0`, except `9.weight[4,177] = +2.5` (action 4 = R+A+B)

How the numbers were chosen (measured on call 000):
- Threshold 9. In recorded normal states (max Q >= 40) where the network released A (action without A), unit 349
  never exceeds 8.8. In stalls at pipe 3/4 its 10th percentile is 11.9 and its median 13.6. So the new unit stays
  silent in normal play and fires in almost every stall.
- Gain 2.5. In stalls, R+A+B trails the best action by p50 2.05, p90 3.3, p99 7.1. At the 10th-percentile activation,
  2.5 x (11.9 - 9) = 7.3, which beats even the p99 shortfall.
- Why R+A+B (not R+B or L+A+B):
  - At a blocked pipe the input is static, so the policy cannot alternate release and press by itself.
  - A constant action that holds A with right lets a random non-A decision (5% x 7/12 = about 2.9% per decision)
    re-arm A. The next R+A+B then jumps.
  - Coming from the left edge, B also builds running speed, which gives a higher jump.
  - A constant action without A would need a random A press, and the network would then cut the jump short.
- The score is the maximum x, so leaving the safe top of pipe 2 cannot lower it: dying at 722 scores the same as being
  stuck at 611.

## Offline check (recorded states of call 000, Q recomputed from the cached conv features)
- Stuck states (max Q < 5): 96.1% change, all to R+A+B. Pipe-3 face, pipe-4 face, pipe-2 top and the x = 812 left edge
  are covered close to 100%.
- Intermediate states (max Q 5-40): 29% change (mostly A / L+A+B -> R+A+B at the pipe faces).
- Normal states (max Q > 40): 0 of 2107 change. Games 0, 7, 8, 9, 11, 14, 16, 25, 27 and 29 are untouched.

## What I expect
- Mario no longer walks away from pipes 3 and 4. He waits at the face holding right + A.
- After a random release (about 34 decisions on average) he jumps over, as games 5, 17, 18 and 24 did.
- The five time-limit games and the games stalled at pipe 4 should reach roughly x 950-1250 (pit 1, the ?-block row).
- Games where the goomba in the gap reaches Mario before a release still die at x about 722 (no loss).
- Expected mean: about +60 to +120 over 758.8. This is a guess and it depends on the goombas between the pipes.
- Unchanged: the 7 deaths at goomba 1 (x about 310), which are a separate A-timing problem that I plan to address next.

Analysis support: six parallel analyst agents studied the baseline trace (their reports are in work/analysis1/).
Their tokens are part of this step.
