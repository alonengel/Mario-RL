# Step 1 — a reactive policy from detectors tied to Mario's own cell

## Idea
Only Q1 - Q0 matters, and A only does something (a) at the moment of take-off and (b) while Mario still rises
(holding = higher/longer jump; once released during the rise the game switches to heavy gravity for good).
So the rule I want is

    A  <=>  NOT falling  AND  ( rising  OR  [standing AND (wall ahead OR enemy ahead OR drop ahead)] )

- "rising -> hold" makes every jump a full jump (about 4 tiles high, 5 tiles long at walking speed): enough for the
  4-high pipes, the 2- and 3-wide pits, and it flies over Goombas.
- "falling -> release" guarantees A is released before landing, so the next press on the ground starts a jump
  (the README: a held A does nothing after landing). It also gives one decision of delay after a landing, which
  avoids pressing A while Mario is still a few pixels in the air.
- triggers only count when a solid cell is under Mario's feet.

## How it is written into the weights
All detectors are 3x3 conv1 filters that contain Mario's newest cell at a fixed place of the patch, with a
"gate": weight A on Mario (and on the solid cell under him) and bias -A (or -2A), so the filter is 0 everywhere
except next to Mario. This makes the policy the same wherever Mario is on the map (I do not know yet in which
column he sits). Channels: frame 3 = newest; class 1 solid, 2 enemy, 3 Mario.

| conv1 | centre of the filter | fires when | value |
|---|---|---|---|
| R  | Mario's feet cell | Mario was one row lower in frame 0, 1 or 2 (cols -1..+1), no solid right above him | 0..3 |
| F  | cell above the feet | in frame 2 Mario was 1 or 2 rows higher (fell during the last decision) | 0..2 |
| G  | cell below the feet | it is solid (diagnostic only) | 0..1 |
| T1 | cell right of the feet (+ solid under feet) | solid 1 or 2 cells ahead in Mario's row | 0..2 |
| T2 | same | enemy 1 or 2 cells ahead, rows -1..+1 | 0..5 |
| T3 | cell below-right of the feet (+ solid under feet) | below-ahead and the cell under it are not solid (pit, or drop >= 2) | 0..1 |

"Feet" = a Mario cell with no Mario cell below it, so big Mario (2 cells) is handled too.
The 3-decision window of R (12 frames) is needed because near the top of a jump Mario moves less than a cell per
decision; with it the release comes less than about 1 px before the top.

conv3: one channel per detector with kernel [.5,1,.5]x[.5,1,.5]; because of stride 2 this counts every map cell
exactly once, so the sum over the 7x8 cells is the detector's value at Mario. Linear 6: unit 0 =
ReLU(R + T1 + T2 + T3 - 10 F); units 1..6 copy R, F, G, T1, T2, T3 (output weight 0, only so that the trace shows what
fired). Linear 8: Q1 = unit 0, Q0 = 0.5. So action 1 iff unit 0 >= 1.

Checked with forward() on 40 hand-made maps (work/test1.py): standing, pipes at 1/2/3 cells, enemies, pits,
rising, falling, just landed, big Mario, other columns — all as intended.

## Why these look-ahead distances
- Enemy: Goomba and Mario close at about 2 px/frame (8 px per decision). First detection at 2 cells = 40-48 px
  between centres; a jump needs about 4 frames to be 16 px up, so there is margin, and under a low ceiling (jump cut
  to about 22 frames) Mario comes down on the Goomba instead of in front of it. 3 cells would be worse under ceilings.
- Wall: 1-2 cells; a blocked Mario just stands and jumps.
- Pit: 1 cell (Mario's centre is in the last ground column): the latest possible take-off, so even shortened
  jumps have the best chance; a full jump (about 85 px) clears the 3-wide pit (48 px).

## What I expect
The all-zero network dies at the first Goomba (x about 300). This one should pass Goombas, pipes and often the
first pit: I expect a mean of roughly 900-1500, with some games reaching the stairs or the flag. Known weak points
that I want to see in the trace: (1) the 5% random actions — a forced jump about 5 cells before a pit lands in
it, a forced release shortens a pit jump; (2) landing next to an enemy after a long jump; (3) Goombas between the
pipes when Mario jumps or walks off a pipe; (4) pressing A while not really on the ground (then A is held and
nothing happens until a release).
