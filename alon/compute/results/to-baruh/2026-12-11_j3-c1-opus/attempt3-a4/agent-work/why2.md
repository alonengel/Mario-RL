# Step 2: keep A held while the gap passes the take-off distance (on top of step 1)

## What step 1 did (call 001, score 1195.6, baseline 1149.2)
The far-gap unit (59) worked as designed: no presses while the gap edge is in cell (6,6). Three games that
used to jump too early now clear pit 1 (ep 7, 10, 11). But six games still die at pit 1 (ep 0, 6, 9, 14,
18, 27), all the same way: Mario now takes off at x 1051-1054 (inside the safe window 1041-1100), holds A for
4 decisions, then RELEASES A in the air at x 1079-1082, which ends the rising part of the jump early; he
comes down at x ~1120, just short of the far edge (needs >= ~1124), and falls in. (Baseline ep 0 died the same
way.) These six are the games where the camera sits ~14 px further left, so Mario is further right on screen.

## Why the release happens
At every one of these release decisions dQ dips to -0.38 .. -0.72 for exactly one decision; one decision later
it is back to +0.85 .. +2.7. The dip comes from unit 489 (-2.0) and unit 290 (-1.0). It happens exactly
when the gap edge enters cell (6,4) of the conv grid: channel 43 at (6,4) = 0.46-0.67 and channel 40 at (6,4)
= 0.65-0.87 at all six release decisions.

## The edit
Conv channels 43 and 40 at cell (6,4) are the same gap-edge detectors as in step 1, one cell closer to Mario
(gap edge at picture columns 44-54 = ~1-4 tiles ahead). Their sum never exceeds 0.18 on any recorded decision
without a gap (baseline and step 1 traces, ~9400 decisions).
Hidden unit 76 never fires (max pre-activation -0.04, weight row norm 0.58). I reuse it:
- `7.weight[76] = 0` except `1.0` on channel 43 cell (6,4) (feature 2134) and `1.0` on channel 40 cell (6,4) (feature 1987)
- `7.bias[76] = -0.3`
- `9.weight[0,76] = -0.6`, `9.weight[1,76] = +0.6`: adds +1.2 * h to Q1 - Q0.
Meaning: "the gap is at take-off distance: press A, and if you are already in the air, keep holding it".
Holding A in the air only makes the jump higher and longer; it cannot start a new jump.

## What I expect
Offline on the step 1 trace this flips exactly 7 decisions, all the mid-air releases at x 1079-1082 (ep 0, 6,
9, 14, 16, 18, 27), each to dQ +0.57 .. +1.35. Nothing else changes (on the baseline trace the only other
flips are the step 1 ones). With the full jump from x ~1052, Mario should land at ~1136, past the gap, so most
of those six games should now pass pit 1 and go on to pit 2 / the goombas at x ~1500. Expected score
+60 to +150 over step 1. At pit 2 (where the gap is in (6,4) while Mario is already in the air) it should only
make jumps longer. Risk: a game that lands just before a gap with A held, inside the (6,4) zone, would now
release later; I found no such case in either trace.
