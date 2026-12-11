# Step 1: veto premature jumps before a pit

## What I saw (baseline, call 000, score 1149.2, 0/30 finished)
- 12 of 30 games die in the first pit (x 1104-1136). I found Mario's height in each recorded picture
  (motion-compensated sprite detector, work/mario_pos.py). In every one of those deaths Mario lands from the
  pipe-4 jump at x~1000-1030 and immediately jumps again at x~1026-1039 (pit 65-78 px ahead) with a *marginal*
  dq = Q1-Q0 of only +0.0..+0.5, holds A, and a full jump (it always covers ~84 px from takeoff to touchdown)
  comes down inside the pit. Takeoffs at x>=1042 survived, takeoffs at x>=1050 survived with margin.
- Close to the pit (32-46 px) the network already has a strong jump response (dq +5..+10), so the fix is to stop
  the early, marginal takeoff and let the network's own near-pit jump happen.
- No existing hidden unit is selective for "pit far ahead"; the early takeoff is a diffuse marginal sum.

## What the conv features offer
Comparing recorded on-ground states with a pit ahead vs. no pit: conv channels 40 and 43 in the bottom feature
row (r6) are clean gap-in-the-ground detectors. They are ~0 everywhere away from pits and move across the 7
feature columns as the pit approaches: column 6 peaks when the pit is ~63-83 px ahead, column 5 at ~35-55 px,
column 4 at ~7-34 px.

## The edit
Hidden unit 59 never activates on any recorded state (pre-activation -0.20 +- 0.04, tiny weights).
I keep its weights and add a detector:
- `7.weight[59]`: +1 on ch40/ch43 at (r6,c5) and (r6,c6), -2 on ch40/ch43 at (r6,c4)  (6 weights)
- `7.bias[59]`: +0.2 (cancels the old offset) - 0.5 (threshold)
- `9.weight[0,59]` += 1.5, `9.weight[1,59]` -= 1.5, so this unit adds -3*U to Q1-Q0.
So U = ReLU(S5 + S6 - 2*S4 - 0.5): "a pit is visible ahead but not yet close" -> do not jump (and release A).

Checks on the 5714 recorded states with the exact forward(): dq changes only at x 1011-1350 (pit approaches),
U is never > 0 away from pits, 85 decisions flip jump->no-jump, 0 flip the other way, and the first change in every
affected game is the premature pit-1 takeoff.

## What I expect
- Mario walks on the ground until the pit is ~35-40 px ahead and then jumps (the network's own strong response),
  touching down ~1145-1150 instead of 1120-1130: most of the 12 pit-1 deaths should disappear.
- Pit 2 takeoffs move from ~45 px to ~35-40 px before the pit, which gives a bit more margin there too.
- The 8 games that die earlier (Goombas at x 298, 663-703, 794-836) are unchanged (same states, same random draws).
- Games that pass pit 1 will mostly meet the next failure points (pit 2 random releases, Goomba pair at x~1500).
- Expected score roughly 1300-1350. Risk: if the network hesitates in the last 30 px before a pit it could now
  walk in; I will check the trace for that.
