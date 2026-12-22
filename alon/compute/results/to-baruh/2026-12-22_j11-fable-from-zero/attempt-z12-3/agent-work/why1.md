# Step 1 — a hand-wired rule controller

## Idea
The network is written as a small rule program, not fitted to anything.
Default action is 3 (right + B). Action 4 (right + A + B) is taken when a rule fires:
Q[3] = 0.5 (bias), Q[4] = sum of the rule units, all other Q = 0.

## How the layers are used
* conv `1` (6 of 32 channels used): `F_f` = "Mario's feet" in frame f = ReLU(Mario(r,c) - Mario(r+1,c)),
  so big Mario (2 cells) counts once; `S3` solid and `E3` enemy of the newest frame.
* conv `3` (18 of 64 channels): pure re-formatting. Each full-resolution cell (r, c) goes to coarse cell
  (r//2, c//2) in one of 4 sub-position channels (kernel entry [r%2+1, c%2+1]), so Linear 6 sees the exact
  cell of Mario's feet, of every solid and every enemy in the newest frame, and the row of the feet in
  frames 0, 1, 2 (2 channels per frame: even / odd row).
* Linear `6`: one unit per rule and per Mario cell, written as ReLU(K * (number of conditions that must
  hold - how many there are) + evidence), K = 64. 342 of 512 units used.
* Linear `8`: Q[4] gets +1 from every rule unit, +2 from the "rising" unit.

## Rules
1. **Rising: keep A held.** W = row1 + 2*row2 - 3*row3 (rows of the feet, 3 = newest). W > 0 exactly when
   the newest change of row was upward within the last 2 decisions. One unit, ReLU(W). This gives full-height
   jumps (needed for the 4-high pipes and the pits) and releases A at the top and on the way down, so A is
   released before landing.
2. **Jump from the ground (family A, one unit per feet cell (r, c), r = 0..10).** Must hold: feet at (r, c),
   solid at (r+1, c), feet in row r in frame 2, feet in rows <= r in frames 1 and 0 (standing for one
   decision and no upward move in the window). The last conditions guarantee one decision without A between
   "held while rising" and a new press, which avoids the "A still held at landing" dead state.
   Evidence (any one is enough):
   * solid at (r, c+1..c+3): pipe, stair or block ahead in Mario's row;
   * enemy at (r, c+1..c+3) or (r+1, c+1..c+3);
   * no ground at (11, c+1): pit starts in the next column (late take-off = longest reach, works at low speed);
   * enemy at (r, c+4), but only if there is no solid at (r-3, c+1) or (r-3, c+2): the early trigger gives a
     second chance when a random action eats the first one, but under a low row of blocks the jump is cut
     short and an early take-off would land in front of the enemy.
3. **Edge of a pit (family B).** Feet at (r, c), stable as above, solid at (r+1, c-1), no solid at (r+1, c)
   and no ground at (11, c): Mario's centre is already over the pit but his back foot may still stand.
   Press A: a last chance when rule 2 was missed.

## Checks made
`work/test1.py`: the weights give exactly the action of the plain-Python rules (`work/ref1.py`) on 20000
made-up static maps (0 mismatches).

## What I expect
This is the first measurement of the real game, so the main value is the trace. I expect Mario to pass the
first Goomba and the pipes in most games and to lose games at enemy groups (landing next to a Goomba after
a full jump) and maybe at the pits. Guess: mean x between 1200 and 2200, a few finished levels.
Things I am unsure about and will read off the trace: where a full running jump lands, whether the 4-high
pipes are cleared, whether A is released early during a rise, and how landings near enemies go.
