# Step 1 - "wall-stuck" circuit: when the network gives up at a pipe, push right and re-press A

## What I saw in the baseline (call 000, score 758.8)
- 5 of 30 games end by the time limit with Mario parked at the left edge of the screen
  (x = 611/612 after failing pipe 3, x = 812 after failing pipe 4), pressing A / left+A+B for ~1900 decisions.
  9 games end at x = 722 (pipe 3), 4 more at about 898 (pipe 4).
- Cause: Mario often arrives at a pipe with A already held (A was pressed in the air). A held on the
  ground does not jump, so he walks into the pipe. The Q values then collapse to about 0 for all actions.
- Only 67 of the 512 hidden units ever fire. In the collapsed states a small set of them carries the
  whole output: 349, 322, 367, 379, 432 (negative, and most negative for action 4 = right+A+B, e.g.
  W9[4,349] = -1.31) against 137, 463, 244, 148, 446 (positive). Net result: Q[4] and Q[3] are the lowest,
  Q[5] and Q[9] the highest -> Mario holds A or retreats to the left edge and never releases A.
- Unit 349 is the cleanest "stuck at a wall" signal: >= 11.5 in 95 % of the collapsed states,
  0 in 99 % of the states with max Q >= 70.
- Evidence that a jump from the pipe base works: episode 5, decisions 156-165. One decision of action 3
  (A released) followed by right+A started a jump at x = 722; the network then recognised the jump itself
  (Q[4] 15-23 against about 10 for the rest), held 4 and cleared pipe 3.
- In the collapsed states at a pipe base Q[4]-Q[3] is about -3 on average and oscillates by +-1 to 3 with
  Mario's walking animation (period about 4 decisions). It is much more negative while he falls along the
  pipe (-9), about -1.4 on the refuge, and +5 to +8 once a jump is rising.

## The edit (two spare units, nothing else touched)
Units 177 and 374 never fire in the baseline (largest pre-activation -8.4 and -6.3, |W9| about 0.1).
I overwrite them with copies of the input row of unit 349 with a shifted bias:
  n1 = ReLU(pre349 - 6),  n2 = ReLU(pre349 - 10),  gate g = (n1 - n2)/4  (0 below 6, 1 above 10).
Output weights: Q[3] += 10*g, Q[4] += 13*g  (W9[3,n1] = 2.5, W9[4,n1] = 3.25, n2 the negatives, other rows 0).
Unit 349 itself, all biases and all other weights are unchanged.

## Why these numbers
- +10 for both right actions: in collapsed states the other actions lead Q[3] by at most about 7,
  so only 3 (right+B, A released) and 4 (right+A+B) remain candidates. Mario stops retreating.
- +3 more for action 4: this centres Q[4]-Q[3] on 0 at a pipe base, so the walking-animation oscillation
  makes him alternate 3 and 4 -> A is released and pressed again within a few decisions -> jump.
  While he falls along a pipe the difference stays negative (3: A is released before landing); on the
  refuge and during a rising jump it is positive (4: go right / keep holding A).
  If the centring is off at some wall he still pushes right, and a random action (5 %) breaks the hold.
- Threshold 6..10 keeps the gate off in normal play: on the recorded baseline states the greedy action
  changes in 1 of 1621 states with max Q >= 70 and 5 of 486 with max Q 40-70, but in 98 % of the collapsed
  states, where the new choice is 3 or 4 in all but 6.

## What I expect
- No more games parked at the left screen edge; pipes 2-4 are cleared sooner after a failed first jump.
- The 5 refuge games and some of the 5 deaths at x = 722 should get further (pipe 4 or beyond).
- Deaths at the first Goomba (7 games, x about 305) are untouched by this step.
- Expected score about 850-950. Risk: more deaths to the Goombas between pipes 3 and 4, which costs nothing
  compared with standing still, because only the furthest x counts.
