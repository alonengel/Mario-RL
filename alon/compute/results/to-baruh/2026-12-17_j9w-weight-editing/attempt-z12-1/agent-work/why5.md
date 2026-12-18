# Step 5 - back to step 3's hold logic, keep the low-block rule, early take-off at every ground-level pit

## What step 4 showed (score 2338, 19 flags - lower than step 3 in mean x)
From the trace of call 003:
- The low-block rule worked: nobody died at x about 1790 any more (6 games in step 3).
- 9 games died between pipe 2 and pipe 4 (2 games in step 3). Cause: my other change, the enemy hold that
  ignores enemies behind a pipe. Comparing the traces of step 3 and step 4 game by game:
  - Step 3: rising beside pipe 2 he keeps A one decision longer because of the Goomba behind the pipe, lands
    on the right half of the pipe top (x about 621), walks straight off and lands about 3 cells BEHIND the
    Goomba, which is walking away. The next jump (first-rise hold, then wall hold for pipe 3, then enemy hold
    for the pair behind pipe 3) carries him over the Goomba and over pipe 3 and ends on the pair. 28 of 30.
  - Step 4: he lands earlier (x about 611), the wait rule now really holds him, he retreats to the left end
    of the pipe top and starts again when the Goomba is far away - which is when it has just turned round at
    pipe 3. By the time he has walked to the edge and dropped (10 decisions) it is one cell in front of him.
    And released early above pipe 3, the long jump comes down on the pair instead of flying on.
  So "enemy behind a pipe does not count" was wrong in this level, and waiting until the enemy is far is worse
  than dropping right behind it.
- 1 game at the four Goombas (two random actions), 1 game at the 3-wide pit (random action at its only
  take-off decision).

## Changes (written by `work/build6.py`, checked by `work/check6.py`)
1. Enemy hold exactly as in step 3 again: inside the per-cell hold units, enemy below him 5-7 columns ahead,
   no wall guard. (With the step-3 options, build6 gives the same decision as the step-3 network on all 23288
   recorded maps of calls 001-003 - checked.)
2. Kept from step 4: the low-block veto on the first rise (floating block 2 rows above in columns c..c+3),
   and gate weight G = 200 / veto weight K = 16.
3. New: at ground level the take-off one cell early (pit starts 2 columns ahead) for every pit, not only for
   pits at most 2 wide. In the traces Mario reaches the 3-wide pit at full speed (107 of 110 approaches at
   12 px per decision, the rest 10-11); from 17-32 px before the edge the held jump is far longer than needed, and
   a random action at one take-off decision now leaves a second one.

Differences to the step-3 network on the recorded maps of calls 002 and 003: only first-rise releases under
low blocks (x 200-400, 1200-2100, 2700) and the earlier press before the 3-wide pit.

## Expectation
Step 3's pipe passage (2 deaths) together with step 4's block passage (0 deaths): about 22-25 flags, mean x
about 2850-3000. The remaining deaths should mostly need a random action at a critical decision.
