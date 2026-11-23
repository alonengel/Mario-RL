# 2026-11-22_node-stage4

Stage-4 zero-shot evaluation (1-1 → 1-2) of the **agreed stage-2 main checkpoints on Alon's node**
(AMD RX 7900 XTX): DDQN proposal `stage2_ddqn_s0–s2`, PPO reward 1/15 `alt9_ppo_rs15_s0–s2` (top
action + ε, and sampled), the 7-action DDQN ablation `alt3_ddqn_7act_s0–s2_r2`, and the fixed-action
references. Runs by Alon; this record copies his files and recomputes the table.

| Field | Value |
|---|---|
| Stage | `stage-4-generalization` |
| Author | runs: Alon (node); copy + analysis: Baruh (agent) |
| Date | 2026-11-22, 23:32–23:42 (Alon's message `2026-11-22T2345_re-decisions-comms-stage4.md`); `summary.json` `started_at` per job |
| Git commit | `27c177e` (`main` at the time; `summary.json` `git`); the 7-action job used a copy of `main` with the 7-action `ACTIONS` line (Alon's message) |
| Machine | Alon's node, AMD Radeon RX 7900 XTX (`summary.json` `device`) |
| Protocol | `eval_generalization.py`, levels 1-1,1-2, 30 episodes, eval seed 1000, ε 0.05, mixed starts ≤ 30, cap 2,000 steps, PPO `--ppo-mode both`, `--reference random` (`summary.json` `args`). Identical to the GTX 1080 records `2026-11-21_main-prelim` and `stage-3-reward-shaping/2026-11-22_main-gtx1080/stage4-shaped` |
| Source of the files | branch `origin/comms` (commit `c98908e` when copied), `alon/compute/results/to-baruh/2026-11-22_stage4-node/<job>/` — `eval_levels.csv`, `metrics.csv`, `summary.json` copied unchanged into `node/<job>/`. Local paths there are already replaced by run names. Logs not copied |

## Analysis
`analysis/node_stage4_stats.py` (numpy + matplotlib) → `analysis/node_stage4.csv` (one row per checkpoint ×
mode × level), `analysis/node_stage4_stats.json` and `analysis/fig_stage4_all.png` (1-1 vs 1-2 bars for
all groups; copied to `public/reports/final/figures/`). Run from the repo root:
```
python public/experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.py
```
It also reads the two GTX 1080 stage-4 records so that all DDQN rows sit in one table.

## Results (mean max_x over 30 episodes; group = mean of the 3 seeds; ratio = 1-2 mean / 1-1 mean)

| Group | 1-1 (s0 / s1 / s2) | 1-2 (s0 / s1 / s2) | Ratio | 1-2 − random | Episodes = "always right + jump" on 1-2 |
|---|---|---|---|---|---|
| DDQN proposal, node | 1,122.1 (1,104.5 / 1,142.6 / 1,119.2) | **447.5** (501.5 / 503.4 / 337.5) | 0.40 | −200.7 | 10 / 3 / 8 |
| PPO 1/15, top action + ε, node | 753.8 (542.3 / 1,111.3 / 607.9) | 390.4 (390.7 / 390.6 / 390.0) | 0.52 | −257.8 | **29 / 30 / 27** |
| PPO 1/15, sampled, node | 853.4 (791.0 / 937.2 / 831.9) | 573.5 (636.6 / 504.7 / 579.1) | 0.67 | −74.7 | 4 / 9 / 5 |
| DDQN 7 actions, node | **1,559.5** (1,600.4 / 1,619.2 / 1,459.0) | 364.9 (240.0 / 529.8 / 324.8) | **0.23** | −189.0 (vs random over 7) | 0 / 0 / 0 |
| DDQN default, GTX 1080 | 996.3 (970.5 / 1,008.4 / 1,010.0) | **448.0** (429.3 / 485.5 / 429.1) | 0.45 | −200.2 | 12 / 9 / 6 |
| DDQN shaped, GTX 1080 | 827.2 (561.9 / 928.0 / 991.8) | 495.5 (515.7 / 643.1 / 327.6) | 0.60 | −152.7 | 11 / 2 / 8 |
| Random, 2 actions | 844.6 | 648.2 | 0.77 | 0 | |
| Random, 7 actions | 742.2 | 553.9 | 0.75 | | |
| Always right | 309.4 | 214.3 | 0.69 | −433.9 | |
| Always right + jump | 474.5 | 390.6 | 0.82 | −257.6 | (30) |

- **Matches Alon's message** in every group number. The ratio here is the ratio of the group
  means; the mean of the per-seed ratios is in the JSON (shaped 0.65, PPO top action 0.57, the rest
  within 0.01).
- **Flags:** only the 7-action DDQN reaches the flag, on 1-1, in 2 / 1 / 1 of 30 episodes. Nothing
  reaches it on 1-2.
- **PPO 1/15 top action = a fixed policy on 1-2:** 29 / 30 / 27 of 30 episodes are identical (max_x
  and length) to the "always right + jump" reference episode with the same index; on 1-1, 23 / 3 / 18.
  Sampled PPO: 4 / 9 / 5 on 1-2.
- **Random over 2 actions is episode-identical** in the two node jobs and the GTX 1080 record
  (`random_2act_episode_identical_node_jobs_and_gtx`), and the always-right reference equals the GTX one
  (309.4 / 214.3).
- **Same DDQN settings, two machines:** node − GTX on 1-2 = −0.5 (per seed +72.2 / +17.9 / −91.6,
  paired CI [−91.6, +72.2]).
- **2,000-step cap on 1-2:** DDQN proposal 3 / 12 / 3, 7-action DDQN 12 / 0 / 2, PPO 0 in both modes.
- The 1-1 column is the final checkpoint only (30 episodes), so it is not the stage-2 score (last
  three eval points): DDQN 1,122.1 here vs 1,175.9 in stage 2.

Between groups (difference of seed means; 95% bootstrap CI, B = 10,000, fresh `default_rng(0)`,
seeds resampled per group = "unpaired", or the 3 per-seed differences = "paired"; `differences` in the JSON):

| Difference | 1-1 | 1-2 |
|---|---|---|
| DDQN − PPO top action (node) | +368.3 [+15.7, +578.4] | +57.0 [−52.7, +112.9] (per seed +110.8 / +112.8 / −52.5) |
| DDQN − PPO sampled (node) | +268.7 [+189.8, +331.1] | **−126.0 [−236.0, −26.7]** (per seed −135.1 / −1.3 / −241.6) |
| PPO sampled − top action (node, paired by checkpoint) | +99.5 [−174.1, +248.7] | +183.0 [+114.1, +245.9] (all 3 seeds positive) |
| DDQN shaped − default (GTX 1080, paired by seed) | −169.1 [−408.6, −18.2] | +47.5 [−101.5, +157.6] |

Share of 1-2 episodes ending before x = 200 (the Goomba pair): DDQN node 0.42, DDQN GTX 0.43, DDQN
shaped 0.34, PPO top action 0.53, PPO sampled 0.30, DDQN 7 actions 0.50; random (2 actions) 0.23,
always right + jump 0.53, always right 0.73.

