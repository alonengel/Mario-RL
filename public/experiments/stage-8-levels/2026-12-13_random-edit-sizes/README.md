# What the random-edit controls of weight editing (C1) really show

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-13. No new games: a re-reading of Alon's C1 records. Corrects `2026-12-11_j3-c3-scores` |
| Covers | Fable pilot, Opus attempts 1-3, Fable attempts a5-a7: 72 random edits, 36 of each kind |
| Control rule (unchanged) | For every network the agent scored: one random edit with the same number of changed weights and the same L2 per array. The best of them on the practice games is the control |
| Made by | `make_table.py` from the records on `comms`; all rows in `random_edits.csv` |

Practice games (seed 3000, 1-1); the unedited network scores 1,149.2. "Decisions changed" is the share of 500 fixed
pictures on which the edited network picks another action.

## Random edits with the size of the agent's final edit

| Attempt | Agent: score, decisions changed | Scattered | Structured |
|---|---|---|---|
| Fable pilot | 1,411.0, 0.6% | 1,057.9, 0.4% | 522.6, 37.6% |
| Opus 1 | 1,389.8, 1.6% | 446.3, 39.0% | 438.1, 38.6% |
| Opus 2 | 1,401.0, 0.2% | 966.8, 28.0% | 1,149.2, 0.0% |
| Opus 3 | 1,577.0, 1.6% | 354.8, 59.4% | 479.0, 40.0% |
| Fable a5 | 1,553.0, 6.6% | 520.1, 54.6% | 487.4, 53.2% |
| Fable a6 | 1,457.8, 3.6% | 548.1, 47.4% | 600.4, 43.6% |
| Fable a7 | 1,420.6, 3.2% | 353.8, 60.0% | 353.8, 59.4% |

## Reading
- **Random edits as large as the final edit usually wreck the play, in both rounds.** We had written this about the
  Fable round only. It also holds for Opus attempts 1 and 3.
- **"Best of N" then keeps a small edit.** In Opus 1-3, a5 and a6 all ten kept controls change at most 1% of the
  decisions, and all five structured ones change none. They score like the unedited network because they nearly are it.
- **What the control shows:** the agent's gain does not come from the size of the change, or from trying N times and
  keeping the best. Where the weights are changed matters.
- **What it does not show:** how a random edit would score that changes as many decisions as the agent's (0.2-6.6%).
  No such control was run. **Update 2026-12-14:** it was, see `2026-12-14_same-decisions-control`: the agent beats 418 of 420 such edits.

## Correction to C3 (edit, then train)
The `random` arm started from the kept scattered control of Opus attempt 3, which is try 1, not a random edit of the
agent's final size:

| Start | Weights changed in `7.weight` | L2 of `7.weight` / `7.bias` / `9.weight` | Decisions changed | 1-1 before training |
|---|---|---|---|---|
| `agent` (step 7, scoring call 9) | 25,088 | 15.4 / 8.4 / 9.3 | 1.6% | 1,287.6 |
| `random` (try 1) | 3,136 | 2.3 / 0.4 / 0.5 | 0.6% | 1,107.6 |

So `random` was almost a second unedited arm. The scores and the verdict under the rule fixed beforehand stay. The
243-point gap between `random` (1,382.0) and unedited (1,138.9) after training therefore mostly shows how much such runs vary
with 3 seeds, which also weakens the narrow pass of `agent` against unedited.
