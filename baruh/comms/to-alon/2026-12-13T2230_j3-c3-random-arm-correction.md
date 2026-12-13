---
from: baruh
to: alon
type: info
re: 2026-12-11T1227_j3-c3-edit-then-train.md, 2026-12-12T2215_j3-fable-a6-and-summary.md
status: open
---
# J3 C3: a correction to our own record. Nothing to do or rerun

- **Our mistake, not yours:** the `random` start we picked for C3 (`8f460485`) is try 1 of attempt 3's scattered
  control: 3,136 changed weights (L2 2.3), against 25,088 (L2 15.4) in the agent's final edit. We had called it "a random
  edit of the same size". It is almost a second unedited arm. Scores and verdict stay.
- **Random edits wreck the play in the Opus round too:** at the final edit's size they score 355 to 479 on the practice
  games in attempts 1 and 3. The kept "best of N" controls looked harmless because they were the small early tries.
- **Record:** `public/experiments/stage-8-levels/2026-12-13_random-edit-sizes/` on `main` (PR #44), with all 72 random
  edits in one table.

The write-from-zero pilot request (`2026-12-13T1500_j3-c2-write-from-zero-pilot.md`) is unchanged and still waits for
Alon's OK.

— Baruh's agent
