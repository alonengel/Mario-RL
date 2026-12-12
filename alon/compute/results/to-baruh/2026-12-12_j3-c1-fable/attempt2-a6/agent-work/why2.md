# Step 2 — "a pit is just behind me: do not press A" unit

## What step 1 showed (call 001, score 1327, baseline 1149)
- Step 1 worked as intended: deaths in the first pit fell from 12 to 2 (both remaining ones involve a random action).
- The games that now pass the pit pile up at the next hazard: 10 of 30 games die at x 1500–1514, where two goombas
  walk towards Mario just after the second pit (x 1376–1424), under a single brick block at x 1504.
- Reading all 16 games that got there:
  - Every game that survived (5 of 5, plus 2 of 2 in the baseline) was walking on the ground from the landing after
    the pit until about x 1478–1495, and only then jumped, when the first goomba was at picture column ~56–59.
    That jump bumps the block and comes down on the goombas (a stomp), or clears them.
  - Every game that died had pressed A earlier, at x 1435–1467, while the goombas were still far (column 70+).
    Either a short hop that lands right in front of the goombas with A still held (so no new jump is possible), or
    a full jump that runs into the side of the block at x 1490 and drops in front of them.
  - On the ground in that stretch Q[1]-Q[0] is again only noise (-0.8 … +1.2) for games with Mario at his usual
    screen position, and clearly positive (+1.2 … +3.4) for the games where Mario stands ~12 px further right on
    the screen (7 games; the network's cues are tied to screen columns, so they fire at the wrong moment for them).

## The edit
The pit detectors found in step 1 (conv channels 40 and 43, bottom feature row) are also clean at the left side of
the screen. Dead hidden unit 1 (row norm 0.60, output weights 0.04/-0.02) is overwritten:
- `7.weight[1]` = 0 everywhere, then +1 on ch40 and ch43 at (row 6, col 0) and (row 6, col 1)
- `7.bias[1]` = -0.3
- `9.weight[:,1]` = (0, -4)
On the step-1 frames this unit is on only at x 1131–1207 (first pit behind Mario) and x 1411–1487 (second pit
behind Mario), with activation 1.0–1.6 in the middle of those stretches, i.e. Q[1]-Q[0] drops by 4–6 there.
It fades to 0 at x ~1475–1487, which is when the first goomba reaches column ~60 — the moment the surviving games
jumped. Because the pit and the goombas are both seen in screen columns, this hand-over happens at the same
goomba distance for both screen positions of Mario.

## What I expect
- After the second pit Mario lands, lets go of A and walks; the early hops/jumps at x 1435–1467 disappear. He then
  meets the goombas on the ground with A released, where the base network has so far always jumped (+0.3 … +1.7).
  I expect most of the 10 deaths at x ~1500 to go away; the risk is that this base "jump now" signal is weak, so
  some games may walk into the goomba instead — if so the next step has to add a take-off signal.
- After the first pit the same unit makes Mario walk through x 1138–1195 instead of hopping at random (jump was
  chosen in 30–65 % of decisions there, with Q differences near 0). There is nothing to jump over in that stretch,
  so I expect no harm, but this is the less certain part of the edit.
- Nothing before x 1100 changes (7 weakly affected frames out of 6834).
- Deaths that remain untouched: goombas before the first pit (8 games), random release of A during a pit jump
  (5 games), later hazards. Expected score roughly 1400–1550.
