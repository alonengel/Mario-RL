# J3 Fable round (weight editing, C1 again on a newer model): all levels

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-12. Adds to `2026-12-11_j2-j8-c1-scores` and `2026-12-11_j3-c3-scores`, which are unchanged |
| Networks | The final edit of each of Alon's three Fable attempts (`claude-fable-5-2`, effort xhigh, Claude Code 2.1.346, auto-memory off), each from the same base `stage2_ddqn_s0`. Checked against `checkpoints/2026-12-12_j3-c1-fable/SHA256SUMS.txt` (35/35 files OK) |
| Scored by | 1-1: Alon's PC. Every other column: Baruh's PC, with `eval_master_table.py --only wsp_fable` |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; greedy; scored once |
| Check | All 3 networks replay Alon's 1-1 games episode by episode here (`repro.csv`) |

## Results

| Network | 1-1 | 1-1 dark sky | 1-2 | 1-3 | 7 test levels (x random, 2 buttons) |
|---|---|---|---|---|---|
| Fable a5 | 1,533.2 | 759.7 | 500.1 | 558.8 | 0.994 |
| Fable a6 | 1,312.3 | 773.2 | 488.5 | 556.6 | 1.099 |
| Fable a7 | 1,454.1 | 693.2 | 463.7 | 559.8 | 1.045 |
| **Fable mean (SD)** | **1,433.2** (111.9) | 742.0 (42.8) | 484.1 (18.6) | 558.4 (1.6) | 1.046 (0.053) |
| Opus C1 mean (SD), for comparison | 1,276.5 (36.7) | 661.2 (70.5) | 510.1 (5.5) | 402.6 (1.5) | 1.026 (0.017) |
| Unedited base | 1,104.5 | 674.1 | 501.5 | 374.3 | 1.038 |
| Random play | 845 | 845 | 648 | 333 | 1.00 |

- **1-3:** all three Fable edits reach about 558 against 374 for the unedited network and 403 for the Opus edits, with
  almost no spread (SD 1.6). The Fable agents wrote "pit ahead: don't jump yet" units, and 1-3 has pits. This was
  not predicted before scoring; it is one base network and one level.
- **1-2 and the 7 test levels:** about the same as the unedited network.
- **Dark sky:** above the unedited network but still below random play.

Per-level numbers: `summary.csv`. Episodes: `jobs/`.
