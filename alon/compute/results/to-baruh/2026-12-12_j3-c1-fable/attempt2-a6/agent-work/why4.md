# Step 4 — take back step 3; instead stop the too-early jump at pipe 2

## What step 3 showed (call 003, score 1236; step 2 was 1390)
Step 3 was a mistake, and the trace shows why — it is not only bad luck.
- My diagnosis was wrong for pipe 2. With the step-3 unit the approach jumps at pipe 2 were held all the way
  (`1111111111`, every value positive), and the same games still ended up stuck at the foot of the pipe
  (8 games, before 9). The real cause is the take-off point: Mario's jump is over after ~84 px and he is back below
  48 px (the height of pipe 2) about 65 px after take-off. The games that clear pipe 2 take off at x 531–545; the
  games that get stuck take off at x 521–530, right after landing from pipe 1, where Q[1]-Q[0] is only +0.0 … +0.8.
  No amount of holding saves a jump that started 10–20 px too early.
- The unit also did harm. The base network lets go of A while Mario is coming down next to a pipe
  (-1 … -2 at pipe columns 57–62), so that he lands with the button released and can jump at once. My unit added
  +1.8 … +2.4 exactly there and overrode this. Example, game 7 at pipe 3: step 2 released at x 667–681, landed,
  jumped at 688 and was stuck for 5 decisions; step 3 pressed at 674 and 681 while still in the air, landed with A
  held and was stuck for 78 decisions. Game 11: 2 -> 43 decisions. A long wait at pipe 3 is dangerous because the
  two goombas beyond it come back: all 5 deaths at x 794–898 in step 3 were games stuck at pipe 3 (2 deaths there
  in step 2).
- Lesson I take from it: a unit that *forbids* A in a place is safe (letting go costs nothing in the air and only
  delays a take-off), a unit that *forces* A is not, because the network's own releases depend on what Mario is
  doing and my scenery detectors cannot see that.

## The edit
I start again from the step-2 network (so the step-3 unit is gone) and overwrite the same dead hidden unit 2 with a
unit of the safe kind, for the real cause at pipe 2:
- `7.weight[2]` = 0, then
  +1 on ch43 at (row 4, col 6): top of a 3-block pipe, i.e. pipe 2 only, pipe's left edge at picture columns 58–66
  +1 on ch60 at (5,6) and ch63 at (6,5): a pipe's left edge at columns 62–68 / 64–70
  -2 on ch60 at (5,5): the same detector one column nearer (columns 52–60) — pipe within jumping range, unit off
  -3 on ch3 at (4,6): top of a 4-block pipe (pipes 3 and 4), unit off
- `7.bias[2]` = -0.5, `9.weight[:,2]` = (0, -3)
Measured on the step-2 frames: at pipe 2 the unit is 1.0–1.2 for pipe columns 64–69 (x ~513–531), 0.2 at columns
63 and 70, and exactly 0 from column 62 down, where the network's own "jump now" starts (+3 at column 60,
+8 … +11 at 54–58). At pipe 3 it is 0; at pipe 4 it reaches 0.6 in 12 frames (columns 69–70).

## What I expect
- In x 512–531 the recorded frames contain 8 "press" decisions; with the unit 1 remains. The five games that took
  off at x 521–530 (9, 14, 16, 18, 27) would instead take off at 536–541, inside the window that clears the pipe.
  So I expect the games stuck at pipe 2 to drop from 9 to about 4 (the rest are caused by random actions).
- Those five games were the ones displaced on the screen afterwards (7 displaced games at the first pit in step 2).
  With fewer of them, fewer mistimed jumps at pipe 3 and at the goombas at x ~1500.
- Side effects I checked on the recorded frames: 28 frames before pipe 1 and ~35 frames on the stairs are lowered
  by at most 1.9 where the network's value is +3 … +16 (no decision changes, except two while stuck on a stair);
  3 decisions before pipe 4 flip from jump to walk, one of them with goombas ahead — a small risk I accept.
- The games before pipe 2 are untouched; everything after is re-shuffled again, so I will judge the step by the
  number of games stuck at pipes 2 and 3 as well as by the score. I expect to be back near the step-2 score or
  somewhat above (1350–1500).
