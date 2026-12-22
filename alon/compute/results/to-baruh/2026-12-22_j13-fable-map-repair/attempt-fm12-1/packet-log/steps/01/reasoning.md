# Step 1 - when Mario stalls, jump to the right; never brake or walk back

## What I saw in the baseline (call 000, score 1496, 4/30 flags)
* The hidden layer is very sparse: about 300 of the 512 units never fire. About 14 units (426, 350, 338, 480, 79,
  454, 508, 116, 180, 60, 63, 266, 90, 57; "BB" below) are on, summing to ~300, whenever Mario advances at his usual
  screen column (6-8). They carry the value (Q about 100) and almost no action preference.
* As soon as Mario stops advancing (against a pipe or stair, pushed back to column <= 5, at the left screen edge) the
  whole layer goes silent: 1-3 units on, all 12 Q within about 0.1 of each other. In that "silent regime" the action
  is decided by `8.bias` and by three left-over units (487, 204, 457) whose output weights happen to favour
  left / idle actions (e.g. W8[:,487] is -0.14 for the left actions but -0.18 for right+A+B, and the unit is at 5-15).
  Result: L+A+B or A for ever. Two games end by the 2000-decision limit like this (x 2227 held against the left wall of
  the valley between the stairs; x 2905, walked back to the left screen edge), and Mario spends long stretches frozen
  at pipes 3 and 4 - three games die at pipe 4 when the Goombas he jumped over come back.
* In the normal regime the left actions are chosen with tiny margins (median 0.15-0.37). The clearest damage is at the
  second pit: every game picks left+B (braking) once or twice at x 1318-1340; the 5 games that brake twice jump too
  slowly and 4 of them fall into the pit (x 1409-1417). Two more games walk back left between pipes 2 and 3 and die on
  the Goomba there.

## The edit
1. `8.weight[:, 487]`, `[:, 204]`, `[:, 457]`: every entry of the column replaced by the column mean. The units keep
   their value contribution but no longer prefer any action. They are almost never on in the normal regime (mean 0.2-0.35).
2. `8.bias[4]` (right+A+B) +0.3, and `8.weight[4, BB]` -0.3/300 each. So right+A+B is the default when nothing else
   speaks, and the bonus cancels itself when the BB units are on (their sum is about 300 in the normal regime).
3. `8.weight[left actions 6,7,8,9, BB]` -2/300 each: a penalty of about 2 on left actions only while Mario is advancing
   (normal regime), nothing in the silent regime.

## What I expect
* Offline on the recorded baseline states: 3566 of 3783 silent-regime decisions flip (nearly all to right+A+B); in the
  normal regime only left choices flip (to right / right+B mostly).
* No more games lost to the time limit by standing still or walking left; Mario pushes right and jumps when stalled.
  If A is already held when he stalls he still has to wait for a random action to release it (about 3 % per decision).
* No braking before pit 2, so fewer deaths at x about 1410.
* Risk: some in-air braking that helped a landing is lost.
