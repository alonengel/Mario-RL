# Step 5: R+A loses 0.5 against the other right actions

Built on step 4 (score 1086.7). Only `9.bias[2]` (R+A) -= 0.5. Relative to the original network: R, R+B +2; R+A +1.5;
R+A+B +1; NOOP, A 0; left/up/down -3.

## What I saw in step 4 (call 005)
- 7 games die between pipes 2 and 3 on almost the same path: R+B at x 514, a fresh **R+A** at x 526 starts the jump over
  pipe 2, R+A+B is held to the apex (x ~610), and Mario comes down at x ~676 exactly where the goomba walks (frames
  show him landing on its side). The paths converge because the goomba spawns relative to the scroll position, so this
  repeats in every game that reaches it this way. The press at x 526 is a near-tie: R+A beats R+B by only 0.23-0.32
  (eps 0, 13); one decision later R+A+B wins by 4.7-8.4. Delaying the jump one decision moves the landing ~12 px
  right, onto or past the goomba instead of into its side.
- 2 of the 3 first-goomba deaths start with a hop at the bush (x 193-201) pressed with R+A, again near-ties
  (R+A - R+B = 0.03 and 0.39); that hop makes Mario still airborne at x ~248 when the real goomba jump is needed.
- Between pipes 2 and 3 the network also re-presses R+A while already falling (x 634-646), which keeps A held at the
  landing.

## Why R+A only
- Strong, needed presses are made with R+A+B and have large margins (pipe jumps 4-8, goomba jump up to 11); weak
  marginal presses are often R+A. Offline on the recorded states (step-4 net), -0.5 on R+A changes ~100 decisions:
  35 fresh R+A presses become R+B (incl. 7 at the bush, 6 at x 440-600 incl. the x 526 press, 12 between pipes 2 and 3),
  26-30 R+A holds simply become R+A+B (A still held), and 11-14 rising holds are cut (the cost).
- Stuck states are unaffected (they choose R+A+B).

## Expected
- Fewer first-goomba deaths and a different landing between pipes 2 and 3 (hopefully on top of / past the goomba).
  The goomba pair at x ~1520 is unchanged. This is a small, targeted change; if it is worse I will go back to step 4.
