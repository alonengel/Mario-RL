# J3 C3 (edit, then train): all levels

> **Correction, 2026-12-13.** The `random` arm below is *not* a random edit of the same size as the AI's final edit. It
> started from the kept control, try 1: 3,136 changed weights (L2 2.3) against 25,088 (L2 15.4), and it changes
> only 0.6% of the decisions. Read it as almost a second unedited arm. Scores and verdict are unchanged; details in
> `../2026-12-13_random-edit-sizes/README.md`. The text below is as first written.

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-11. Adds to `2026-12-11_j2-j8-c1-scores`, which is unchanged |
| Networks | 9 DDQN runs by Alon (200k steps each, seeds 100-102), started from three networks of C1 attempt 3: the AI's edit (`agent`), the unedited network (`base`), a random edit of the same size (`random`). Checked against `checkpoints/2026-12-11_j3-c3/SHA256SUMS.txt` |
| Scored by | 1-1: Alon's PC. Every other column: Baruh's PC, with `eval_master_table.py --only wsp_c3_agent,wsp_c3_base,wsp_c3_random` |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; final network, scored once |
| Check | All 9 networks replay Alon's 1-1 games episode by episode here (`repro.csv`) |

## Rule (fixed in the job message before any run) and verdict
Main score: final 1-1 score. The edit helps training if every `agent` seed is above every seed of the other arm and
the mean gap is larger than that arm's SD.

| Arm | 1-1, seeds 100 / 101 / 102 | Mean (SD) |
|---|---|---|
| agent | 1,410.5 / 1,671.3 / 1,395.0 | **1,492.3** (155.2) |
| random edit | 1,492.5 / 1,362.5 / 1,291.0 | 1,382.0 (102.2) |
| unedited | 1,220.8 / 1,393.8 / 802.2 | 1,138.9 (304.2) |

- **vs unedited:** passes, by a hair (lowest agent 1,395.0 > highest unedited 1,393.8; gap 353 > 304).
- **vs random edit:** fails (random seed 100, 1,492.5, is above two agent seeds).
- **Verdict:** no detectable benefit of the AI's edit over a random edit of the same size.

## Other columns (not judged)

| Arm | 1-1 dark sky | 1-2 | 1-3 | 7 test levels (x random, 2 buttons) |
|---|---|---|---|---|
| agent | 599.7 | 551.2 | 442.8 | 0.996 |
| random edit | 698.0 | 468.0 | 403.2 | 0.914 |
| unedited | 794.0 | 532.5 | 421.3 | 0.958 |

Per-level numbers: `summary.csv`. Episodes: `jobs/`.
