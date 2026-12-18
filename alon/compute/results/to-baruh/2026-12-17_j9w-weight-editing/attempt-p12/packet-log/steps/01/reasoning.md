# Step 1: remove the action preferences of the "stalled" hidden units

## What I found in the baseline (call 000, score 758.8)
- Only 67 of the 512 hidden units ever fire. Two groups matter here:
  - "value / moving" units (79, 92, 102, 132, 166, 170, 179, 234, 248, 267, 280, ...): on while Mario is moving, they carry Q of about 100.
  - "stalled" units 137, 322, 349, 367, 379, 432, 463: pre-activation about +8 to +25 when the picture is static
    (Mario standing against a pipe, or standing at the left edge of the screen), about 0 at medium speed and strongly
    negative at running speed. They are off in the start scene of the level.
- When Mario is stalled all 12 Q values are about 0 and within 1 of each other. The policy there is noise: mostly action 5 (A)
  and 9 (left+A+B). 81% of all baseline decisions were of this kind: 5 games stood still until the 2000-decision limit
  (4 of them after falling short of pipe 3 at x=722, 1 at pipe 4 at x=898), others wandered left for a long time.
- Why it is noise: units 148 and 446 are always on and give action 4 (right+A+B) about +15 to +20. The stalled units were
  trained to cancel exactly that (unit 349 has -1.05 on action 4, unit 367 -0.73, 322 -0.38, 432 -0.38) and to prefer
  left+A (7, 9). The network learned "when stuck, nothing works", because a held A button does not jump again.
- The game needs: push right and hold A. A jump starts as soon as A has been released once (the 5% random actions do that,
  on average every 34 decisions), and a standing jump with A held does clear the 4-block pipes (episode 18 of the baseline
  did exactly this after a random action). Walking left or pressing only A never helps.

## The edit
For the 7 stalled units (137, 322, 349, 367, 379, 432, 463) I set the whole column of `9.weight` to the mean of that column.
Each unit keeps its effect on the value but no longer prefers any action. Nothing else is changed (84 weights).

## What I expect
- Checked on the recorded baseline states (no game played): in every stalled state the best action becomes 4 (right+A+B)
  with a margin of 8 to 17; the start scene is unchanged (5% of decisions differ); at running speed 11% of decisions change,
  almost all of them to action 4 in states where the network's value had already collapsed.
- Mario no longer walks back to the left edge and no longer stands still for the rest of the game. At a pipe wall he keeps
  pushing right with A held and jumps after the next random release. I expect the time-limit games to disappear and
  the games that ended at x=722 / 898 by standing still to get further: score about 800 to 900.
- Not fixed by this step: deaths at the first goomba (7 of 30 games, A pressed in the air and still held on landing), and
  the quick deaths by the goomba between pipes 2 and 3.
