# Step 2: release A when landing in front of goomba 1 (9.weight[R+A+B, unit 122] -= 0.18)

Built on step 1 (log/steps/01/network.npz). Only one weight changes: `9.weight[4,122]`, from -0.5955 to -0.7755.

## What I saw
- 7 of 30 games die at x 305-313 against the first goomba, in the baseline (call 000) and again in step 1 (call 001),
  which did not touch them.
- The network has a jump trigger for goomba 1: its first A press (after a decision without A) comes when the goomba is
  about 70-82 px ahead.
  - All 21 recorded survivors pressed it while standing, which gives a real jump over the goomba.
  - 5 of the 7 victims (games 0, 8, 11, 16, 27) pressed it while still in the air, coming down from an earlier
    pointless jump. That press does nothing.
  - A then stays held (R+A+B / R+A) through the landing, so no jump can start, and the goomba walks into Mario.
  - The other two victims: game 7 had random A presses in mid-air; in game 29 a random release cut the jump short.
- At the landing decision, Q falls from about 95 to 41-60, but R+A+B still beats R+B by only 0.8-3.8.
- Unit 122 is a sparse "goomba close while Mario is low" unit.
  - It is active in only 1.6% of recorded states, at 14.5-24.3 at all six landing decisions.
  - It is about 0 at the network's normal jump trigger (0 in 14 of the 21 ground triggers, at most 7.8 in the others).
  - Its W9 column is flat (about -0.6 for every action), so today it has no say in "hold A or not".

## The change
Lower Q[R+A+B] by 0.18 x h122.
- At the landings this makes the release action (R+B, or noop) the greedy choice for one decision.
- At the next decision the network already prefers R+A, L+A or R+A+B. Since A is now released, that press starts a
  real jump while the goomba is 22-49 px away.

How 0.18 was chosen (per unit of activation, from the measured margins):
- Each landing flips above margin / h122: 0.053, 0.082, 0.103, 0.122, 0.150, 0.158. So the value must exceed 0.158.
- The smallest value that would stop one of the network's real ground jumps at goomba 1 is 0.415, so stay well
  below that.
- The network's own second-chance R+A+B one decision after a landing flips at about 0.209.
- 0.18 sits inside the window 0.158-0.209 and is 2.3x below the limit for real jumps.

## Offline check (recorded states)
- Call 000: 16 greedy decisions change. The 6 victim landings become R+B or noop, with the follow-up A action kept.
  The rest are near-tie changes in mid-air around the goomba pair after pipe 3 (x 763-804).
  No change at any of the 21 ground triggers.
- Call 001 (step-1 network): 13 changes. The same 6 landings, plus near-ties (base margins 0.01-0.27) at x 771-975.

## What I expect
- 4-6 of the 7 goomba-1 deaths should now jump over or onto the goomba and go on to the pipes, where most games
  currently reach x 700-1500.
- Rough guess: +50 to +100 on the mean.
- Risks:
  - The jumps start closer to the goomba (22-49 px) than any recorded one.
  - The brick row overhead at x 320-400 may cut a jump short.
  - The near-tie side changes after pipe 3 re-roll a few games that currently do well.
