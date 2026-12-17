# Step 2: when blocked at a pipe, keep A held (ground and air) - fixes the short-hop loop of step 1

Edit (9.weight only, measured against base.npz): for the 5 "blocked" units 322, 349, 432, 379, 367,
W9[a, h] += R +0.03, RA +0.04, RB +0.03, RAB +0.03 (step 1 had R +0.035, RA +0.03, RB +0.042, RAB +0.03).
So all right-moving actions still get the "blocked: go right" bonus of step 1, but right+A now gets the
largest one, and the extra right+B / right bonus of step 1 is removed.

## What step 1 did (call 001, score 848.8)
- The time-limit traps are gone (0 of 30, was 5), and the games that went left at pipe 3 in the baseline now pass it.
- But Mario spends very long times blocked at pipe 3: 2014 decisions over 9 games (game 12: 549, game 28: 524, game 4: 389).
- I measured Mario's height next to the pipe from the pictures (lowest non-sky row in the 5 columns left of the pipe;
  ground = rows 68-71, pipe top = row 50). In game 12 there is an 8-decision loop: on landing the network presses
  right+A (a jump starts), holds it for 3 decisions, then picks right+B / right while still rising (rows 58 then 55),
  so A is released, the jump stops at about 47 px (the pipe needs about 66 px), Mario falls back and the loop repeats.
- Over all 1646 pipe states of call 001: on the ground step 1 picks RA 948 / RB 154 (holds A, so no new jump), in the air
  (rows 56-64) it picks RB 204 / R 108 / RA 41. So the extra RB/R bonus of step 1 releases A exactly when it must stay held,
  and does not release it on the ground. It is the opposite of what is needed.
- I looked for a unit that separates "standing at the pipe" from "in the air next to it" (to release only on the ground).
  Units 335, 463, 244 are higher near the ground, but their ranges overlap (ground 5th percentile is below the air median),
  and rising vs falling at the same height look almost the same in all units. A ground-only release cannot be built
  cleanly from these units.

## Why this edit
Holding A while blocked gives a full-height jump every time a jump starts. A new jump starts after any A release;
the test games release A by themselves (a random action 5% of the time, 7 of 12 actions have no A),
about once every 34 decisions. That is far better than the step-1 loop of short hops that never clears the pipe.
On the recorded pipe states (call 001) the new weights choose RA/RAB in 1128 of 1129 ground states, 460 of 462 air states
below the pipe top, and RA/RAB above it. In normal play (max Q >= 15) 47 of 2567 decisions change, mostly A or noop
to a right move, in the pipe area.

## What I expect
Faster and more reliable crossing of pipes 3 and 4 (no short-hop loops), the same protection against the left-edge traps.
The score should go up from 848.8, but the 30-game score is noisy (about +-70), because small changes earlier
shift the timing with the Goombas between the pipes, which kill about 1/3 of the games there.
