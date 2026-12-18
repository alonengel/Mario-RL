# Step 2 — hop up the stairs from standstill; release a jump that would end in a pit

Step 1 scored 2033.5 (4/30 flags). Where its 26 lost games ended, read from the trace of call 000:

| x | games | what happened |
|---|---|---|
| 2003-2013 | 10 | full jump over the first Goomba pair of the 4-Goomba group lands right in front of the second pair |
| 2468-2470 | 6 | second stairs: full jump from the 3rd step, taken almost from standstill, drifts over the 2-wide top and comes down in the pit |
| 1397-1412 | 5 | 3-wide pit: 4x a random forced jump 70-95 px before the pit (full jump = 84 px), 1x a random release during the pit jump |
| 1527 | 2 | Goomba pair under a brick (head bump, lands beside them) |
| 296, 1221, 1803 | 3 | random jumps / head bump next to enemies |

Things measured in that trace (statistics only): walking and flying are 7 px per decision; a jump held for k
decisions (k = 1..7) is back on the ground after k + 5 decisions, so it is 42 px long for k = 1, 49 for k = 2 and
84 px (12 decisions) when fully held; row sequence of a full jump from the ground: 9,8,7,7,6,6,6,6,7,8,9,10.
Mario sits in map column 7 or 8 (93 %), sometimes 6, 9, 10.

This step repairs the 2nd and 3rd line. The Goomba group needs about 10 px of timing precision and is left for later.

## A. Stairs
On a stair step the next step is a wall exactly 1 cell high directly next to Mario. The old trigger T1 (solid 1 or 2
cells ahead) started a full jump at once. From the 3rd step of the second stairs that jump (speed lost against the
wall) is 55-65 px long and ends in the pit behind the 2-wide top.
New: T1 is split into three conv1 detectors (all with the gate "Mario at the left, solid under him"):
- `T1far`: solid 2 cells ahead in Mario's row and the cell between free -> full jump as before (pipes, first stair step
  seen from the ground).
- `T1tall`: solid next to Mario and solid above it (wall >= 2 high) -> full jump as before.
- `T1step`: solid next to Mario, nothing above it, and frame 1 (two decisions ago) shows the same thing in the same
  cells (Mario there, wall there) -> Mario stands still against a 1-high step -> jump.
- `CUTSTEP` (weight -10 into the jump unit): first decision after such a jump (Mario one row above the block he stood
  on, the step now below-ahead, frame 2 shows him standing right below with the step next to him) -> release. A jump
  held for 1 decision rises 2 cells and from standstill drifts about 10 px: it lands on the next step.
So Mario climbs one step per hop, always from standstill, lands on the left part of the 2-wide top, walks to its
last column and there the old drop trigger T3 gives the full jump over the pit, now with walking speed.
The "same picture two decisions ago" test also means he never hops while still moving fast (a fast hop from the 3rd
step would land at the very edge of the top).

## B. Forced jumps before a pit
A jump released after 1 (2) decisions lands 42 (49) px after take-off instead of 84. If Mario is in the air on
row 9 or 8 (first or second decision of a jump from ground level; when he falls through these rows the output is
0 anyway) and the first column of a pit is 4, 5 or 6 columns ahead, a full jump would land in the pit or on its last
10 px (too late for the pit jump), while the short one lands at least 10 px before it. With the pit 3 or fewer
columns ahead the full jump is the better choice (it clears a 2-wide pit), so nothing changes there.
- conv1 `Mair`: Mario's feet with no solid (and no Mario) under them. conv1 `PITL`: a cell that is empty, has solid
  at its left and whose lower neighbour is outside the map (1 minus the sum of the 4 classes) = first pit column
  on row 12.
- conv3 keeps these two at full resolution (single taps: channel `X_ab` cell (R,C) = X at map cell (2R+a, 2C+b)).
- hidden `cutpit{x}` for Mario column x = 0..11: ReLU(Mair(8,x) + Mair(9,x) + PITL(12,x+4) + PITL(12,x+5) +
  PITL(12,x+6) - 1), output weight -10 on Q1.

Everything else is step 1. Checked with forward(): 57 hand-made maps (work/test2.py), and on the 8916 recorded
decisions of call 000 the new network differs from the old one in 89, all 1 -> 0: 18 at x 1274-1313 (the forced jumps
before the 3-wide pit, including all four that died there), 10 at x 2300-2399 (jump from the ground to the second stairs
becomes a hop), the rest on the three stairs (waiting for standstill, releasing the hop).

## Expectation
The 4 pit deaths and most of the 6 stair deaths should disappear; those games then meet later dangers. The Goomba
group still stops about half of the games that reach it. I expect about 2250-2450 and 7-10 flags. Risk: the hops are
new behaviour on all three stairs (16 steps); if a hop fails to get onto a step Mario just tries again.
