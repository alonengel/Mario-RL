# Step 7: get out of the dip between the first two staircases (x ~2226), on top of step 6

## What step 6 showed (call 008, score 1537.53)
Two games (ep 6 and ep 16) end on the 2000-decision time limit at x 2226. The frames show why: Mario has dropped from the
top of the first (rising) staircase into the 2-tile-wide dip in front of the second (falling) staircase, and stands
against its 4-block wall. There the network's dQ is constant at about -0.1 (it never presses). The only presses are the
5% random actions, which last one decision and give a hop far too low for a 4-block wall, so he stays there ~1550
decisions. In contrast, ep 0 (calls 002-006) also fell into this dip but its dQ there was positive; after one random
release, its next press started a full held jump and Mario climbed the wall within ~6 decisions. So a full jump from
the floor of the dip does get out; the network just has to press.

## What in the network marks this spot
No single conv feature is exclusive to the dip, but five are very strong there: c3(6,1) ~3.4, c7(6,0) ~2.5,
c20(6,2) ~2.0, c25(4,3) ~2.0, c53(0,0) ~1.1. Their sum is ~11 in the dip (above 8 in 98% of the dip decisions) and
never above 8 anywhere else in the 7 recorded calls (~51000 decisions; maximum 7.2, at x 2250).

## The edit
Hidden unit 238 never fires in the baseline (max pre-activation -0.09, weight row norm 0.59). Reused as "stuck in the dip":
- `7.weight[238] = 0` except +1.0 on each of those five features; `7.bias[238] = -8`
- `9.weight[0,238] = -0.25`, `9.weight[1,238] = +0.25` (adds +0.5 * h to Q1-Q0; h ~ 3 in the dip, so about +1.5).

## Expected effect
Offline on the step 6 trace this flips only decisions of ep 6 and ep 16 standing in the dip at x 2226 (no -> press);
nothing else in any recorded game changes. Pressing there (A released) starts a full jump; the network's own dQ is
positive while Mario rises (as in ep 0), so he should climb out and continue to the second staircase pair and pit 3
(x ~2448). If a jump fails and he lands holding A, he waits for a random release as ep 0 did (tens of decisions)
instead of being stuck for good. Expected: ep 6 and 16 gain a few hundred px each (+15 to +40 on the mean).
