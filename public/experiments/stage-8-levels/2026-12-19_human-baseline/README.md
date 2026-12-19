# A person in the 12-button table

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-19 |
| Author | Michel (play, recorder), Baruh's agent (check, table row) |
| Data | `michel/human_baseline/`: 40 recorded games on 1-1, 12 button choices, 2026-12-18 |

**Which games count:** all 40, practice included (decided by Baruh, 2026-12-19).

| Games | Mean of the furthest x |
|---|---|
| 1-10 | 839 |
| 11-20 | 1,014 |
| 21-30 | 1,317 |
| 31-40 | 1,466 |
| **All 40 (the table row)** | **1,159** (SE 104, median 1,226), 1 of 40 finishes |

For scale on 1-1 with 12 buttons: random play 561, basic DDQN 916, map DDQN 2,651. All 40 recordings were replayed on Baruh's PC and gave the same results.

**Limits.** One person and one level. The test differs from the agents': no random start, no 5% random presses, and a decision every frame instead of every fourth. The mean includes
learning during the 40 games, while agents are scored after training. It is a yardstick, not a measure of what people can reach.
