# Step 1 — a reactive controller written by hand

## What I learned first (baseline call 000, all-zero network, score 353.8)
Statistics of the recorded maps only (no weights involved):
- Mario stands in row 10, the ground is rows 11-12, he is in column 7 (5-8 while the screen catches up, 3 at the start).
- Walking is 7 px per decision. A 1-decision press gives rows 10,9,8,8,8,9,10 (a hop of about 33 px, 6 decisions);
  a 2-decision press from standstill reaches the top of the 3-high pipe. So the height is set by how long A is held.
- Holding right only, Mario dies at the first Goomba (x 297) or stays stuck at pipe 2 (x 594).

## Design
conv1 = local 3x3 features, conv2 = carries them unchanged to the Linear layer (4 "phase" filters per feature for
full resolution, or one 2x2-sum filter when only a count is needed), Linear 6 = one rule per unit, Linear 8 = sum:
`Q1 - Q0 = -0.5 + (rules that want A) - 100 * LANDED`, Q0 = 0.

conv1 features (newest map unless said):
- `feet`  Mario cell with no Mario cell under it (so big Mario counts once)
- `solid`, `enemy` copies
- `air`   feet cell with no solid directly under it; `air_prev` the same one decision earlier
- `wadj`  feet cell and solid in the cell to its right
- `wdiag` feet cell, no solid under it, solid down-right

Rules (Linear 6 units):
1. **WALL** = count(wadj): press A when a wall is in the next cell. On the ground this starts the jump; in the air it
   keeps A down while he rises along the wall. **WDIAG** = count(wdiag) keeps A down one row longer, until his centre is
   a full cell above the wall top; without it the jump at a 4-high pipe would be cut at about 60 px (needs 64).
   So the jump height adapts to the wall: low for a stair step, full for the tall pipes.
2. **LANDED** = ReLU(air_prev - air), weight -100: the first decision after he comes down is always action 0. A is then
   released after every landing, which the game needs before the next jump can start (otherwise a held A blocks all
   jumps and the map, which does not show the button, would never change).
3. **PIT(m)** = ReLU(2*[Mario in column m] - solid[11, m] - solid[11, m+1]): the ground row is missing under or right
   ahead of him. Starts the jump 10-16 px before the edge and holds A while he is over the hole (full jump, about 88 px).
   **PIT2(m)**: in the air and the hole is 2 columns ahead: also hold, so that a random jump just before a pit
   becomes a full jump instead of a hop into the hole.
4. **ENEMY(y, m)** = ReLU(20*feet[y, m] - 20 + enemies in the zone): one unit per Mario position. Zone = his own row,
   1-3 columns ahead (jump starts 40-63 px before a Goomba; they close at about 9 px per decision, so he is 45-70 px up
   when they cross), plus all lower rows, 0-5 columns ahead (he is on a pipe/blocks or in the air and the enemy is
   below: jump off the pipe over it instead of dropping in front of it, and keep A down while passing over).
   Enemies above him are ignored (Goombas on the high bricks).

No rule looks at old maps except LANDED, and nothing presses A on flat empty ground.

## Check
`work/check1.py` runs `forward()` on all 8437 recorded baseline stacks: the network equals the same rules written in
plain numpy (max difference 0).

## Expectation
He should pass the first Goomba and all four pipes, and jump the pits. I expect many games to reach the stairs
(x > 2100) and some to finish; failures I expect: landing next to a Goomba, the Goombas between the pipes, and jumps
cut by the 5 % random actions at the pits. Guess: mean x 1500-2500.
