# Step 3: the step-1 behaviour at pipes, but only when Mario is clearly blocked (a gated "blocked" unit)

## Edit
Hidden unit 0 is never active in base.npz (0.0 in all 21 328 recorded states of calls 000-002), so it can be reused
without changing anything else. I set
- `7.weight[0] = 0.1 * (7.weight[322] + 7.weight[349] + 7.weight[432] + 7.weight[379] + 7.weight[367])`
- `7.bias[0]  = 0.1 * (sum of the same 5 biases - 30)`
so unit 0 = ReLU(0.1 * (S - 30)), where S = sum of the pre-activations of the 5 "blocked" units found in step 1.
- `9.weight[:, 0] = 0`, except R +0.65, RA +0.55, RB +0.85, RAB +0.50 (= per unit of S above 30: R +0.065, RA +0.055, RB +0.085, RAB +0.05).
Nothing else changes: the step-1 / step-2 edits of the 5 units' W9 columns are removed (back to base).

## Why
1. Step 1 vs step 2 (pipe 3), counting games that reached x >= 715:
   - baseline: 20 reached, 11 passed; step 1: 13 reached, 13 passed (median 103 decisions there); step 2: 15 reached, 12 passed (median 34).
   - The 3 step-2 failures (games 1, 13, 19) are all the same: Mario jumps over the Goomba between pipes 2 and 3, lands at pipe 3
     with A still held, holds right+A (no new jump possible) and the Goomba walks into him within 5 decisions (seen in the pictures).
     With the step-1 weights, the same games got right+B at arrival (A released), then short hops, and the hop landed on
     the Goomba (it disappears from my Goomba detector), then the pipe was crossed later.
   - So the step-1 pipe behaviour (release A often, short hops) is safer than step 2 (hold A, full jumps), even if slower.
     I also checked that no unit separates "on the ground at the pipe" from "in the air next to it" well enough to get both.
2. But the step-1 bonus is proportional to S everywhere, and S is not 0 outside blocked states (S > 10 in 16% of normal
   states). That changed near-tie decisions far from any pipe (for example games 5, 21, 29 already differed at x = 32-123) and in the
   approach to pipe 3: 14 of 287 decisions in x 600-715 changed (A to RAB, noop to RB). Deaths at the Goomba before pipe 3 went
   from 3 of 23 (baseline) to 10 of 23 (step 1) and 7 of 22 (step 2). I cannot prove this is caused by those changes,
   but they are side effects I did not intend.
3. A threshold removes them: in normal play (max Q >= 15) the gate is > 0 in only 3-5% of states, all at x 600-920 next to the pipes;
   in blocked states (max Q < 5) it is > 0 in 99%. Changed decisions vs base in normal play: 5-6 per call (step 1: about 50),
   0 of 287 in the Goomba zone x 600-715.
4. The bonus sizes were chosen so that the behaviour at the pipes is the same as step 1 (measured on the recorded pipe states,
   by Mario's height from the pictures): release of A at pipe 3 on the ground 17% / in the air 85-90% (step 1: 12% / 80-84%),
   pipe 4: 49% / 83-88% (step 1: 47% / 83-88%). In the left-edge traps (x = 612 and 812) the choice is RB (run right), and in
   blocked states 98% of the choices are right moves. At the step-2 Goomba arrivals of games 13 and 19 it chooses RB, like step 1.
5. The 0.1 scale keeps the weight change small; decisions are identical to the unscaled version on all recorded states.

## What I expect
Same pipe behaviour as step 1 (no traps, pipe 3 passed after hops), and the base network's own behaviour everywhere else,
in particular at the Goomba between pipes 2 and 3. Expected score about step 1 (848.8) or better; the 30-game score is noisy
(about +-70 for one network, more for a difference).
