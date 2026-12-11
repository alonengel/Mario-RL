# Step 6: take off when the ? block landmark is centred, not while it is still entering (x ~1480-1500), on top of step 5

## What steps 4-5 showed (calls 005/006, score 1401 -> 1444)
The wait unit (418) makes every game arrive at the goombas under the floating ? block on the ground with A released;
the network then takes off by itself. Whether that take-off works depends on exactly when it happens. I tabulated, for
all 15 such take-offs, the value of the landmark cell c25(3,0) (the same channel-25 ruler as step 4; it rises as the
landmark enters the cell, peaks ~0.7 when it is centred, then falls):
- take-off at the peak (c25(3,0) >= 0.65): ep 10, 11, 15, 16, 27 -> 5 of 5 passed;
- take-off while it is still rising (0.47-0.60): ep 1, 5, 21, 23 passed; ep 3, 6, 7, 9, 18, 20 died (4 of 10).
The frames of the deaths show why: one decision too early, Mario's jump meets the ? block's side (x stalls at ~1490-1496)
instead of bumping it from below, and he drops in front of the goombas. This holds for both camera offsets, because the
ruler is in screen coordinates like the goombas' spawn timing.

## The edit
Two hidden units that never fire in the baseline (319: max pre-activation -0.04; 134: -0.11; row norms 0.59) make a
"bump" on c0 = c25(3,0):
- unit 319 = ReLU(c0 - 0.3), dQ weight -4 (`9.weight[0,319] = +2`, `9.weight[1,319] = -2`)
- unit 134 = ReLU(c0 - 0.5), dQ weight +12 (`9.weight[0,134] = -6`, `9.weight[1,134] = +6`)
- net push on Q1-Q0 measured on recorded decisions at x 1440-1530: -0.62 for c0 in [0.4,0.5), -0.40 in [0.5,0.6),
  +0.16 in [0.6,0.65), +0.90 in [0.65,0.75): wait while the landmark enters the cell, jump when it is centred.
- both units also get the two vetoes of unit 418 (c58(1,0), c3(1,0)) and two more, c13(6,6) and c50(6,6), which are
  active (median ~0.8-1.3) where c25(3,0) also lights up at x ~2030-2100 (the first staircase coming into view) and
  are exactly 0 at x 1440-1530. Vetoes can only switch the units off.
Outside x 1440-1530 the two units fire on 2 of ~44000 recorded decisions (at most 0.06).

## Evidence
Offline on the step 5 trace: 9 flips, all press -> no press, all rising-phase take-offs at x 1477-1494 (ep 0, 3, 5, 6, 7,
9, 20, 21, 23), each moved by one decision to the centred position. Because 4 of those 9 games already passed, I scored
it as a trial first (call 007): 1537.53 (step 5: 1443.97), 2 games finish the level (ep 15 and ep 20). All 5 games that
used to die at the block now pass it (ep 3 -> 1947, 6 -> 2226, 7 -> 2012, 9 -> 2469, 20 -> flag); of the 4 that already
passed, ep 21 and 23 now die just after it (~1528) and ep 0 and 5 die later on. I expect this step to reproduce 1537.53.
New systematic problem: ep 6 and 16 end on the time limit at x 2226, in the dip between the first two staircases, where
the network never presses (dQ ~ -0.1).
