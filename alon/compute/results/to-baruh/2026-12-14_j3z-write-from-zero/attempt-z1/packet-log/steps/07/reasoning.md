# Step 7 — two more repeatable patterns (fast jump from the 3rd stair step; A blocked after a 2-row landing)

Step 6 scored 2702 (20/30 at the flag). All 10 deaths of call 006 contain a random action except one (a hop under
bricks that started at the far end of "3 columns ahead"). Two of them follow a pattern that a rule can cover:

1. **Game 12, x 2473 (stairs pit).** A random press on the 3rd step while he moves at full speed (7 px/decision).
   Step 5 lets A go in row 5 above the stairs (so that the slow hop from the wall of the 3rd step ends on the
   plateau), which turns this fast jump into a 52-px hop that passes the 32-px plateau and falls into the hole.
   A full jump at that speed carries 88 px and lands beyond the hole.
   - `pat2` (hold A in the air when the hole starts 1-2 columns ahead) now also covers row 5 (was rows 0-4).
     The hop from the wall starts at the left of the plateau: two decisions later he is still over the 3rd step
     (hole 3 columns ahead), so it is let go as before; a later press does nothing.
   - `pat3(m)` (new): in rows 0-5, hole starts exactly 3 columns ahead **and that screen column was still ground two
     frames ago** (solid_prev2): the screen has scrolled within 2 decisions, i.e. he is moving fast -> hold A.
     Standing at a wall the screen does not scroll, so the slow hop is not affected.
2. **Game 19, x 698 (pipes 2-3).** He drops off pipe 2 (2-row drop -> one decision without A), a random action
   presses A on exactly that decision while he is still in the air, so A is blocked; my rule then presses for the
   Goomba every decision and nothing happens. The same game died this way in every step.
   - `retry3(m)` (-200): third look with solid under him after a fall that ended with a 2-row drop (in the air in
     rows 0-8 three frames back), an enemy was 1-3 columns ahead on the previous look (so A was pressed) and he is
     still on the ground -> one decision without A; the next press starts the jump.
   This is the same idea as `retry`/`retryb`, for the landing type that first waits one decision.

## Check
- `work/check7.py`: forward() equals the plain-numpy rules on the 37082 recorded stacks of calls 004-006 (max
  difference 0). 488 of 512 Linear units used.
- `work/diffrules.py check6 check7 006`: on all 13025 recorded decisions of step 6 the two rule sets differ in exactly
  two: game 12 step 394 (now hold) and game 19 step 109 (now no A). So the other 28 games will replay exactly as in
  step 6; only these two can change.

## Expectation
2702 plus whatever games 12 and 19 gain (at most about +100). On new games these two patterns are rare
(a few percent together); most of the remaining losses are single random actions at the 3-wide pit and next to
Goomba groups, which I see no rule for.
