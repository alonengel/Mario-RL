# Step 3: a "release" zone between "too far" and "take off now" (on top of step 2)

## What step 2 showed (call 002, score 1296.5)
- Unit 76 (gap edge in conv cell (6,4) -> press / keep holding A) fixed the mid-air releases: ep 0, 6, 9, 14,
  18, 27 now clear pit 1 (ep 0 reached x 2473).
- One loss, ep 16: a random press at x 1047 came while Mario was still in the air, so he landed holding A.
  Standing at the edge with the gap in (6,4), unit 76 kept dQ positive, so A was never released and no new
  jump could start; he walked into the gap. (In step 1 the network had released at 1082 and re-jumped.)
- Pit 2: the network takes off when the gap edge is at picture columns 55-57 (x 1327-1333), the very start of
  the safe window. From all recorded pit-2 jumps: full-hold take-offs at x 1328..1357 clear it, 1327 does not
  (ep 11 died that way twice). Ep 4, 7, 24 died after a random release shortly after such an early take-off.
  Games whose take-off came later (x 1341-1357) all passed.

## Idea
The same gap-edge "ruler" (conv channels 43 and 40 along the bottom row of the 7x7 grid) gives three zones:
(6,6) far: don't press (unit 59, step 1); (6,5) medium: release / don't press (new); (6,4) near: press and
hold (unit 76, step 2). A release zone right before the press zone gives Mario the release-then-press
sequence he needs even when he arrives holding A (the ep 16 case), and it moves the take-off at both pits to
the gap-edge columns ~49-53: pit 1 x ~1063-1085, pit 2 x ~1336-1349, both inside the safe windows
(1041-1100 and 1328-1372). I could not find a conv feature that tells "on the ground" from "in the air"
consistently for both camera offsets, so zones are the way to get the alternation.

## The edit
Hidden unit 285 never fires in the baseline (max pre-activation -0.06; weight row norm 0.59). Reused as:
- `7.weight[285] = 0` except `2.0` on channel 43 cell (6,5) (feature 2148) and `1.0` on channel 40 cell (6,5) (2001)
- `7.bias[285] = -0.6` (channel 40 at (6,5) is at most 0.41 without a gap; channel 43 is 0)
- `9.weight[0,285] = +1.0`, `9.weight[1,285] = -1.0`: adds -2.0 * h to Q1 - Q0.
By the mean tuning curves h is ~1.4-1.5 with the gap edge at columns 55-60, ~0.4 at 52-54, 0 elsewhere.

## Evidence
Offline on the step 2 trace this flips 57 decisions, all press -> no press, all with the gap edge in cell (6,5)
(every early take-off at both pits). Because that changes every pit approach, I first scored it as a trial
(call 003): 1374.87, and for the first time a game finished the level (ep 1). Pit deaths went from 8 to 5;
ep 7 and 11 now clear pit 2, ep 16 clears pit 1 again. The 5 remaining pit deaths each have a random action
at the critical moment (random release right after take-off: ep 2, 4, 24; random presses inside the release
zone: ep 14, 25). I expect this step to reproduce 1374.87 (the test games are deterministic).
Next problem: the pair of goombas under the floating block at x ~1500 now kills 11 of 30 games.
