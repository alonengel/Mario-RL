# Master table, the missing cells + the stage-8 test scores of the 22-level networks

| Field | Value |
|---|---|
| Stage / author / date | stage 8, Baruh, 2026-12-10 |
| Code | `public/project/scripts/eval_master_table.py` (+ `src/innovation_eval/master_table.py`), branch `baruh/master-table-evals`. Jobs ran on `da7af81` / `6ea203c`; `summary.csv` / `repro.csv` here were regenerated from the job CSVs by this record's commit and are byte-identical to the ones the runs wrote |
| Protocol | every job: 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; score = mean max_x. Final networks only, each scored once (no selection on these numbers). PPO: deterministic (headline) and sampled; DDQN / hybrid / box solver: greedy; vietnh1009: argmax |
| Compute | CPU only, evaluation only (no training) |
| Jobs | 346 planned, 346 done (`jobs/`, one CSV per job, 30 episode rows). The 3 map-DDQN networks (Alon's J2) are not downloaded yet: their jobs are not planned |

## What was scored (cells)

| Cell | Networks | Where |
|---|---|---|
| A1 `b2_next` | the 9 B2 next-state-code PPO networks (3 encoders x 3 seeds) | 1-1 dark sky |
| A2 `hybrid` | the 3 DDQN+PPO hybrid pairs, beta 0.5 | 1-1 dark sky |
| A3 `levels22` | the 7 22-level networks (many22 x3, color22 x3: 7 buttons; many22-b12: 12 buttons) | 1-1 dark sky |
| A4 `viet` | vietnh1009's 1-1 network | 1-1 dark sky |
| B `viet` | the same, plain, with `eval_same_noise.py`'s disturbances (2-button random presses) | 7 test levels |
| B7 `viet7` | the same, with 7-button random presses (as our simple7 agents / the simple7 random reference) | 7 test levels |
| check `repro` | reproductions of recorded numbers + a color control (recolor wrapper changing nothing == plain env) | 1-1 |
| F `fill` | the remaining table gaps: viet 1-2 / 1-3; 22-level nets 1-2 / 1-3; b2_next, hybrid, Alon's PPO on 6 levels on the test levels; WSP repair net (J3 step 1) and its base, plain + dark sky on 1-1..1-3 + test levels; B4 box solver (fine tables) dark sky 1-1 + 1-2 / 1-3 / test levels | see `summary.csv` |

"Dark sky" = the 1-1 sky color (104, 136, 252) -> black on the RGB frame, before each network's own preprocessing.
Test levels: 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1. `test7_ratio` = per network, the mean over the 7 levels of
(agent mean max_x / random mean max_x with the same buttons); the row is the mean (SD) over networks.

## Main numbers (from `summary.csv`)

| Cell | Group | Mode | Score | SD over nets | n |
|---|---|---|---|---|---|
| A1 1-1 dark sky | b2_next | deterministic | 627.0 | 145.5 | 9 |
| A2 1-1 dark sky | hybrid_b0.5 | greedy | 1059.3 | 252.5 | 3 |
| A3 1-1 dark sky | many22 | deterministic | 1029.8 | 176.8 | 3 |
| A3 1-1 dark sky | color22 | deterministic | 925.8 | 66.2 | 3 |
| A3 1-1 dark sky | many22_b12 | deterministic | 813.0 | - | 1 |
| A4 1-1 dark sky | viet_1_1 | deterministic | 621.2 | - | 1 |
| B test7 mean max_x | viet_1_1 | deterministic | 404.9 | - | 1 |
| B7 test7 mean max_x | viet7_1_1 | deterministic | 369.1 | - | 1 |
| F 1-1 dark sky | b4_fine | greedy | 2605.5 | 39.9 | 3 |
| F test7_ratio | b2_next | deterministic | 0.867 | 0.079 | 9 |
| F test7_ratio | hybrid_b0.5 | greedy | 0.940 | 0.113 | 3 |
| F test7_ratio | b4_fine | greedy | 0.910 | 0.023 | 3 |
| F test7_ratio | ppo_6levels | deterministic | 1.598 (1.230 without 4-2, a training level) | 0.183 | 3 |
| F test7_ratio | wsp_repair / wsp_base | greedy | 1.024 / 1.038 | - | 1 |

- Dark sky costs every pixel network about half or more of its 1-1 score (e.g. many22 2109 -> 1030, color22 2700 -> 926); the box solver (reads RAM) is unchanged by it
  (2605.5 vs its recorded plain 1-1).
- `ppo_6levels` is trained on 4-2; without 4-2 it is 1.230, still the best 2-button row on the test levels.
  **Correction (2026-12-14):** 2-1 is also one of its six training levels. Without 2-1 and 4-2 it is **1.076** (1.071 / 1.058 / 1.098,
  top action, 5 levels), so the 1.230 overstates how well it carries over. Computed from `summary.csv` and the 2-button random scores.
- The WSP repair (J3 step 1) gains on 1-1 plain (1284.6 vs 1104.5), little under dark sky (704.6 vs 674.1), and
  not on the test levels (1.024 vs 1.038).

## Stage-8 test scores of the 22-level networks (`test7-scoring/`)

`test7-scoring/test7_scores.txt` is the output of `analyze_test7.py` (main score = mean over the 7 test levels of
max_x / random max_x, same buttons). Per arm, deterministic (SD over networks):

| Arm | Score | SD | n |
|---|---|---|---|
| many22-b12 (12 buttons) | 1.623 | - | 1 |
| color22 | 1.218 | 0.107 | 3 |
| many22 | 1.208 | 0.067 | 3 |
| one-level PPO g0.9 (2 buttons) | 1.032 | 0.027 | 3 |
| decision model (Laya) | 0.903 | - | 1 |

The many-vs-one rule waits for the "one" networks (Alon's J8). Inputs copied (small files only):
`stage-8-levels/test7/<net>/{metrics.csv,summary.json}`, `stage-8-levels/random-ref/<buttons>/metrics.csv`
(right2: see its `NOTE.txt`), `stage-8-levels/master-table/ppo_g09_s1*/`, `stage-9-decision/laya/<level>/summary.json`.
The per-episode `eval_levels.csv` files stay in `runs/`.

## How to run

```
python -I public/project/scripts/eval_master_table.py --list                 # networks found / missing + sha256
python -I public/project/scripts/eval_master_table.py --plan                 # jobs done / to run per family
python -I public/project/scripts/eval_master_table.py                        # run what is missing (resumable)
python -I public/project/scripts/eval_master_table.py --only fill            # one family / group / network
python -I public/project/scripts/eval_master_table.py --report-to <dir>      # repro.csv + summary.csv only, no jobs
python -I public/experiments/stage-8-levels/2026-12-10_master-table/test7-scoring/analyze_test7.py
```

Results go to `runs/master-table/` (`jobs/`, `repro.csv`, `summary.csv`). `repro.csv` / `summary.csv` always
cover the full plan, also with `--only`.

## Reproduction checks (`repro.csv`, episode by episode, all 11 identical)

| Network | Mode | Condition | Level | Got | Reference |
|---|---|---|---|---|---|
| viet_1_1 | deterministic | plain | 1-1 | 1918.9 | `2026-12-08_researchers/episodes_same_noise.csv` |
| hybrid_b0.5_s0 | greedy | plain | 1-1 | 1972.6 | b3 hybrid record, job CSV |
| ppo-enc-next_nr_1-1_s0 | deterministic | plain | 1-1 | 1861.5 | b2 encoders record |
| ppo_g09_s10 | deterministic | dark sky | 1-1 | 706.4 | b0 recolor record |
| ppo-color22_s0 | deterministic | control | 1-1 | 2699.7 | this run's plain job (wrapper changes nothing) |
| viet_1_1 | deterministic | plain | 1-2 | 386.9 | researchers record |
| ppo-many22_s0 | deterministic | plain | 1-1 | 2109.4 | `eval_generalization.py` run |
| ppo-color22_s0 | deterministic | plain | 1-1 | 2699.7 | `eval_generalization.py` run |
| wsp_j3_step1 | greedy | plain | 1-1 | 1284.6 | Alon's J3 step 3 `final-agent/episodes.csv` |
| wsp_j3_base | greedy | plain | 1-1 | 1104.5 | Alon's J3 step 3 `final-base/episodes.csv` |
| b4_fine_s0 | greedy | dark sky | 1-1 | 2595.0 | b4 exact-solver record (plain; it reads RAM) |

Pending: map_ddqn s0-s2 greedy plain 1-1 vs Alon's J2 stage-4 `eval_levels.csv` (2416.97 / 2107.6 / 2267.9; run on
cuda) - planned in the script, skipped until the networks are downloaded.

## Limits
- Single networks (viet, b12, WSP) have no seed spread; 30 episodes give an SE of roughly 100-200 per cell.
- The right2 random reference on the test levels is a re-labelled run (see `NOTE.txt`); same protocol.
- `repro.csv`'s `reference` column holds absolute paths of the machine that ran it.
