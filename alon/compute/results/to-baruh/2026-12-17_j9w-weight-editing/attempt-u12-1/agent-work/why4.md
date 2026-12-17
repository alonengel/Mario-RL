# Step 4: no braking on/over a tall pipe (pit-1 deaths) + release A at the fatal first-Goomba landings

Built on step 3 (log/steps/03/network.npz = work/try3.npz, score 1020.6). Two thresholded-copy edits in dead units,
both derived from calls 0-4. Nothing was searched or fitted; sizes come from recorded activation distributions and Q
gaps.

## Why
1. **Pit 1** (gap x 1104-1136) killed 4 games in call 4 and is the most common late death.
   - The network's own deaths there (6 unique in calls 0-4: c0 e26, c1/c2 e1, c4 e1, e5, e12, e13) all follow one
     chain. Mario brakes with L+A on top of and above pipe 4, which drops the speed from 12 to 3-7 px/decision. He
     lands short (x 957-986) beside the pipe and makes a coin-flip hop (A-preference +0.03..+0.7). He presses A
     again in the air and lands holding A. He then cannot start the long jump he wants, and runs into the gap.
   - Approaches with 0-1 brakes had 1 network hop in 22 and no network-caused death. Approaches with 2+ brakes had 11
     hops and 6 deaths (Fisher p = 0.0008 for hops, 0.011 for deaths). In call 3, which had no Left at all, all 8
     crossings landed at 987-1004 and no hop followed.
   - The network's long jump from d 62-101 crossed pit 1 in 29 of 30 uncut cases.
   - Unit 227 (high in the air over and behind tall pipes) separates the braking decisions cleanly. Among greedy-Left
     decisions, pre227 is at most 15.19 before pipe 3, which includes every pipe-2 apex brake (those must stay). It is
     at most 15.08 after x 965, but above 16 on 97 of the 99 braking decisions on/over pipe 4.
   - Edit: dead unit 12 = relu(pre227 - 16), lowering L, L+A, L+B and L+A+B by 3.0. Needed per unit: quartiles
     0.14/0.24/0.41, and 1.3-2.0 at the weakest first brakes.
   - A Left veto can only change decisions whose greedy action is Left, and the replacements (R+A, R+A+B, A, up, noop)
     keep the speed.
2. **First Goomba**: 3 deaths in call 4 (games 0, 8, 27).
   - A hop at x 182-202 lands at x 271-275 with A held, and the network keeps holding A into the Goomba.
   - There is no general landing signal in the network (checked over all units, cells and conv features). Here,
     though, the Goomba's distance separates these landings from every take-off. Unit 122 ("Goomba ahead on the
     ground") is 20.6-24.3 at these landings but at most 18.36 at every recorded take-off (all calls).
   - Edit: dead units 5 and 6 = relu(pre122 - 18.5) and relu(pre122 - 20.5), pushing R+B by +5.75 and -5.75. This
     gives a capped push of 0 below 18.5 and 11.5 above 20.5.
   - The cap matters. After the release, step 3's unit-122 vote for A grows above 11.5 on the next decision
     (13.3-15.7), so the network presses A once and the jump starts, instead of being released forever.

## Expected effect
Offline replay on all recorded observations of calls 0-4 (exact forward()), against step 3:
- 25 / 31 / 34 / 26 / 37 decisions change. 121 are Left -> non-Left and none are non-Left -> Left.
- No take-off is delayed and no early-ascent hold is cut (the one listed cut is at the apex of a jump from the
  pipe-4 top).
- All pipe-2 apex brakes are kept, and so are all step-1/2/3 pivots, except the intended first-Goomba A-held holds.
- In call 4, games 1, 5, 12 and 13 first change at their first brake on pipe 4. Without the braking they should land
  at ~994-1012, where the network took the long jump in 27 of 29 recorded approaches.
- In call 4, games 0, 8 and 27 release A at their landing (x 271-275) and should jump one decision later, with the
  Goomba ~35-45 px ahead. That jump is untested.

Expectations and risks:
- I expect about +20..+35 from pit 1 and up to +20..+40 from the first Goomba if the late jumps pass.
- The braking veto also removes some braking at the pipe-3 edge (24 of 83 rows). That re-rolls several games,
  including the two best of call 4.
- The first-Goomba release depends partly on the ?-block flash phase, like step 2's unit 10.
