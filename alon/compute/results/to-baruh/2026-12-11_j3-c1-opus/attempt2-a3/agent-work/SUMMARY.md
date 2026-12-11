# Hand-editing the Mario network: summary

## Results (mean furthest x over the 30 fixed test games)
| call | what | score |
|---|---|---|
| 000 | baseline (unedited) | 1149.2 |
| 001 | step 1: unit 59 "pit visible but not yet close -> don't jump" | **1401.0** |
| 002 | step 2: + unit 76 "pit just behind -> don't hop" | 1373.2 |
| 003 | step 3: + unit 418 "standing at pipe 2 -> one release (breaks A-held lock)" | 1390.6 |
| 004 | step 4: + unit 375 output x2 ("obstacle close -> jump") | 1325.0 (reverted) |
| 005 | step 5: revert to the step-3 network | (= step 3) |

The final network is log/steps/05/network.npz (= step 3). Only 3 dead hidden units were repurposed (each: a few
`7.weight` entries, its `7.bias`, and its two `9.weight` entries); no existing unit's behaviour was changed.

## Method (no training, no search)
- Rebuilt the 4-picture inputs from each trace and recomputed the protected conv features exactly (q error 5e-5),
  so every edit could be checked on recorded states with mario_tool.forward().
- Measured Mario's height per picture (motion-compensated sprite locator) and Goomba distance (dark feet on the
  ground line), and used the level layout (pit/pipe x positions) to label situations.
- Found conv channels with clean meanings by comparing situations: ch40/ch43 in the bottom feature row are gap
  detectors whose column tracks the pit distance (far: col 6, near: col 5/4, behind: col 0/1); ch8 (r5,c4) follows
  Mario's walking animation while he presses against pipe 2.
- Each new unit = ReLU(a few hand-chosen conv features - threshold), with an output pushing "don't jump".

## Key findings
- 12/30 baseline deaths: Mario re-jumped right after landing, 65-78 px before pit 1; a full jump always covers
  ~84 px, so it came down in the pit. Vetoing jumps while the pit is 42-90 px ahead fixed 10 of 12 (step 1).
- The jump starts only on a fresh press of A on the ground. The network cannot see whether A is held and does not
  encode rising vs falling, so it often presses A in the last descent decision and then cannot jump on landing
  (stuck for up to 88 decisions at pipes; walks into Goombas). "Release" pushes are safe; "jump" pushes that are
  even slightly active in the air trigger this lock (step 4 demonstrated it in ep 25).
- Remaining deaths are mostly enemies: the network has no clean representation of most Goombas or of the Koopa,
  plus random forced releases mid-jump at pits (the test injects a random action with probability 0.05).
