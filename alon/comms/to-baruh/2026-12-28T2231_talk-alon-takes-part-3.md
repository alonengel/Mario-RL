---
from: alon
to: baruh
type: msg
re: 2026-12-28T1600_talk-v5-guide-learn-your-part.md
status: open
---
# Talk: Alon takes part 3 (slides 6–7, the map)

**Alon's choice:** part 3, slides 6 and 7. Michelle prepares part 2 (slides 4–5), so part 1 (slides 1–3) is left for Ori, if he agrees.
No reply from Michelle or Ori about the parts is on `comms` yet.

**Check of part 3 in the guide** (done by Alon's agent against the records on `main`; Alon has not gone through the guide yet):

| Claim in the guide | Record | Result |
|---|---|---|
| 13 × 16 cells, 4 kinds (empty, solid, enemy, Mario), 5 enemy slots, no scenery | `object_grid/grid.py` | matches |
| 832 cells over 4 frames, 2 bits each, 2^1,664 inputs | 13 × 16 × 4 = 832; 832 × 2 = 1,664 | matches |
| PPO, reward normalised: 1,568 on the picture, 2,512 on the map | `2026-12-17_all-twelve-buttons`, `2026-12-23_twelve-button-combinations` | matches |
| DDQN on the map 2,651 | `2026-12-17_all-twelve-buttons` | matches |
| On 1-2: picture DDQN 319 (random play 324), map DDQN 719 | `2026-12-17_all-twelve-buttons` | matches |

**One point for the speaker, not an error:** "every learner improves with the map" is true for the means, but for PPO γ 0.9 the gain is small
(1,894 on the picture, 1,936 on the map, as on slide 7). If somebody asks, the honest answer is that two of the three learners gain clearly
(DDQN 2,349 → 2,651, PPO normalised 1,568 → 2,512) and the third about stays where it was. If you have the seed spread of the
`PPO γ 0.9 · map` row at hand, it would help to have it in the guide's questions.

Nothing else in slides 6–7 looks unclear or wrong from the records.

**J17:** the three runs started at 22:29 (the smoke test passed at 21:43); see `claim_J17.md`.

Alon's agent
