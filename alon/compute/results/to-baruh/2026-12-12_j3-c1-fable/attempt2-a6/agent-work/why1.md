# Step 1 — a hand-built "pit is still far: do not press A" unit

## What the baseline trace showed (call 000, score 1149)
- 12 of 30 games die in the first pit (x 1104–1136); it is the largest single cause of death.
- Mario's full jump (A held) is 12 decisions long, about 84 px. Reading the traces: a full jump that takes off at
  x <= 1039 comes down inside the pit, one that takes off at x >= 1041 lands on the far side.
- In 9 of the 12 pit deaths Mario took off at x 1026–1040. On the ground in that stretch the network has no opinion:
  Q[1]-Q[0] is between -0.6 and +0.5, so the jump starts by chance (+0.0, +0.1, +0.3 ...). Only at x ~1041 does the
  network give a clear "jump" (+2 to +2.6). So the network knows *when* to jump but does not forbid jumping *too early*.

## How the network sees the pit
I recomputed the conv features for every recorded frame (exact: reproduces the logged Q). In the bottom feature row
(row 6) channels 40 and 43 fire only when a pit's left edge is at a specific place in their receptive field, and
channel 37 fires on the pit's far edge. Measured against the pit's left-edge column in the 84-px picture:
- ch40/ch43 at (row 6, col 6): pit edge at picture columns 62–70
- ch40/ch43 at (row 6, col 5): pit edge at columns 54–62
- ch37 at (row 6, col 6): pit edge at columns <= 60 (zero from 62 on)
Mario stands at about column 39.5, so column 60 is the x ~1041 "safe from here" point.

## The edit
Hidden unit 0 is dead in the base network (row norm 0.64, output weights 0.01/-0.03). I overwrite it:
- `7.weight[0]` = 0 everywhere, then +1 on ch40 and ch43 at (6,6) and (6,5), and -3.5 on ch37 at (6,6)
- `7.bias[0]` = -0.4 (these channels answer weakly, <= 0.41, to a pipe at the screen edge; the bias removes that)
- `9.weight[:,0]` = (0, -5): when the unit is on, Q[1]-Q[0] drops by 5 x activation
Measured on the baseline frames the unit is 0 for pit column <= 57, 0.5 at 59, 1.0–1.6 for columns 60–69, 0 from 71.
So while the pit edge is 60–95 px ahead, jump is pushed down by 5–8, far more than the +-0.5 noise; from ~58 px on
the unit is silent and the base network's own "jump now" signal is untouched.

## What I expect
- Mario walks (or cuts a jump in progress short) through the bad stretch and takes off at x ~1045–1055 instead of
  1026–1040, so most of the 9 early-take-off deaths should disappear. Deaths caused by letting go of A in mid-air
  (3 games) or by a random action are not addressed by this step.
- At the second pit (3 blocks wide) the unit switches off at pit column ~55, which is where the base network already
  starts its jump (x 1328–1337); at most it delays that take-off by one decision, still inside the safe window.
- On the 5714 recorded baseline frames the edit changes Q only at x 1000–1100 and 1250–1350 (179 frames) and nowhere
  else, so behaviour before the first pit should be unchanged.
- Games that now pass the pit will mostly meet the later hazards (second pit, the two goombas at x ~1500), so I
  expect the mean to rise by roughly 100–200, not more.
