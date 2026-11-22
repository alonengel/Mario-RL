# 2026-11-22_node-decisions

Stage-2 **main runs** with the agreed settings (decisions 1–9 agreed by Baruh and Alon on
2026-11-22), plus every decision alternative, all on Alon's node (AMD RX 7900 XTX). Main comparison:
DDQN `stage2_ddqn_s0–2` vs PPO at reward scale 1/15 `alt9_ppo_rs15_s0–2`. Write-up:
[`reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md`](../../../reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md).
Decisions: [`stages/stage-2-dqn-vs-ppo/README.md`](../../../stages/stage-2-dqn-vs-ppo/README.md#decisions-for-the-team).

The run data are **not copied** here. They are in the repo, in Alon's folder (read-only for
everyone else):
- `alon/compute/results/to-baruh/2026-11-21_stage2-ddqn-1M/stage2_ddqn_s{0,1,2}/` (DDQN main)
- `alon/compute/results/to-baruh/2026-11-21_stage2-ppo-1M/stage2_ppo_s{0,1,2}/` (PPO scale 1.0, now
  the decision-9 ablation)
- `alon/compute/results/to-baruh/2026-11-22_stage2-decisions/` (one folder per alternative run;
  `alt9_ppo_rs15_s{0,1,2}` = the **PPO main runs**; `finals.csv`; `eval-variants/` for decisions 5
  and 8)

Each run folder has `eval.csv`, `summary.json`, `metrics.csv.gz` (PPO also `progress.csv.gz`).
Checkpoints stay on the node (Alon copies any that are needed).

| Field | Value |
|---|---|
| Stage | `stage-2-dqn-vs-ppo` |
| Author | runs: Alon (node); this record and the recomputation: Baruh (agent) |
| Date | runs 2026-11-20 22:03 (DDQN s0) to 2026-11-22 (last alternatives); record 2026-11-22 |
| Git commit | `git.commit` in each `summary.json` (set by the node from `MARIO_COMMIT`): `0a9ef5d` for DDQN main s0, all PPO runs except NatureCNN; `0a9ef5d+alon-compact-replay` for DDQN main s1/s2 and the decision-1/2 runs; `0a9ef5d+alon-compact-replay+7actions` for the 7-action runs; `0a9ef5d+alon-naturecnn` for the NatureCNN runs. `0a9ef5d` = PR #4, whose training code is unchanged on `main`. The compact buffer (PR #8) draws byte-identical batches (Alon's `compact_replay_check.py`) |
| Machine | Alon's node: AMD Radeon RX 7900 XTX, ROCm/HIP 7.16.26385, torch 2.14.0+rocm10.1.0, Python 3.14.3, numpy 2.5.4, gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1, SB3 2.9.2, Windows 10 (`versions` / `device` of each `summary.json`) |
| Config | the `config` block of each `summary.json` (not copied); flags below |
| Seeds | 0, 1, 2 for every variant |
| Total steps per seed | DDQN 1,000,000; PPO 1,000,448 (977 rollouts × 1,024) |
| Wall time (incl. eval) | DDQN main 8,397 / 7,891 / 7,962 s (s0 alone, s1 + s2 side by side); PPO 1/15 1,548 / 1,561 / 2,384 s (one at a time); all runs: `scores.csv` |
| Heavy outputs | node: checkpoints at every eval point + final (Alon) |

## Commands
As in Baruh's job drafts (`baruh/jobs-drafts/stage-2/`), run by Alon through the node's restricted start:
```
# DDQN main (decisions 1-4, 7): s = 0, 1, 2
python -u public/project/scripts/train_baseline_ddqn.py --out {out} --seed <s> --total-steps 1000000 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fast-layers --fused-adam --device cuda --print-every 50

# PPO main (decision 9 = reward scale 1/15): s = 0, 1, 2
python -u public/project/scripts/train_ppo.py --out {out} --seed <s> --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --fast-layers --fused-adam --device cuda --reward-scale 0.0666667
```
`config.run.reward_scale` = 0.06666666666666667 in the three `alt9_ppo_rs15` summaries. The
alternatives change one flag each (`summary.json` `config`): decision 1 `--eps-min 0.1` (at 100k),
the same reaching 0.1 at 200k, or `--eps-schedule` tutorial; decision 2 gamma 0.99; decision 3
`SIMPLE_MOVEMENT` (Alon's 7-action copy, `+7actions`); decision 6 `--n-envs 16` or SB3 `NatureCNN`
(`+alon-naturecnn`); the PPO scale-1.0 runs are the command above without `--reward-scale`.
Decisions 5 and 8 re-evaluate the saved checkpoints of the main/ablation runs with
`alon/compute/eval_variants.py` (sticky p = 0.25, `start_mode="actions"`, sampled PPO actions);
Alon's harness reproduced the training-time `eval.csv` (60 of 60 episodes) before changing anything.

Recomputation (this folder, numpy + matplotlib only, writes only next to itself):
```
A:\courses\reinforcement learning\project\venvs\mario-cu126\Scripts\python.exe -I public/experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/node_stats.py
```

## Question
Under the agreed stage-2 protocol (1M agent steps, 1-1, default reward, 2 actions, eval every 50k
with ε 0.05 + mixed starts 0–30, seed 1000), which algorithm is ahead, and what does each decision
alternative change?

## Results
Score = mean max_x over the episodes of the **last 3 eval points** (30 per run; flag at about
3,160). Mean ± sample std over 3 seeds; seed-bootstrap 95% CI (B = 10,000, rng seed 0). From
`analysis/groups.csv` / `seed_stats.json`.

| Variant | s0 / s1 / s2 | Mean ± std [95% CI] | Completions (of 90) |
|---|---|---|---|
| **DDQN, agreed (main)** | 1191.8 / 1077.2 / 1258.7 | **1175.9 ± 91.8** [1077.2, 1258.7] | 0 |
| **PPO, scale 1/15 (main)** | 636.3 / 1028.7 / 714.6 | **793.2 ± 207.7** [636.3, 1028.7] | 0 |
| PPO, scale 1.0 (ablation, decision 9) | 800.6 / 589.6 / 522.3 | 637.5 ± 145.2 | 0 |
| DDQN ε → 0.1 at 100k (1) | 607.9 / 898.5 / 808.5 | 771.6 ± 148.8 | 0 |
| DDQN ε → 0.1 at 200k (1) | 844.4 / 1066.5 / 1036.4 | 982.4 ± 120.5 | 0 |
| DDQN ε tutorial (1) | 494.8 / 743.9 / 734.3 | 657.7 ± 141.1 | 0 |
| DDQN γ 0.99 (2) | 790.1 / 510.3 / 959.7 | 753.4 ± 226.9 | 0 |
| DDQN 7 actions (3, extra result) | 1624.8 / 1569.9 / 1403.9 | 1532.9 ± 115.0 | 2 |
| PPO 16 envs (6, scale 1.0) | 778.2 / 612.6 / 577.9 | 656.2 ± 107.1 | 0 |
| PPO NatureCNN (6, scale 1.0) | 594.9 / 661.8 / 785.9 | 680.9 ± 96.9 | 0 |
| DDQN eval `start_mode=actions` (5) | 1434.6 / 1104.4 / 1200.4 | 1246.5 ± 169.9 | 1 |
| DDQN eval sticky p 0.25 (5) | 958.1 / 1012.7 / 1159.9 | 1043.6 ± 104.4 | 0 |
| PPO 1.0 eval `start_mode=actions` (5) | 883.0 / 474.5 / 502.3 | 619.9 ± 228.2 | 0 |
| PPO 1.0 eval sticky p 0.25 (5) | 735.6 / 596.5 / 499.5 | 610.5 ± 118.7 | 0 |
| PPO 1.0 eval sampled (8) | 855.0 / 468.3 / 730.7 | 684.7 ± 197.4 | 0 |
| PPO 1/15 eval sampled (8) | 709.5 / 881.1 / 684.6 | 758.4 ± 107.0 | 0 |
| DDQN, GTX 1080 (replication) | 1147.6 / 980.0 / 926.8 | 1018.2 ± 115.2 | 1 |
| PPO 1.0, GTX 1080 (replication) | 545.7 / 624.0 / 755.3 | 641.7 ± 105.9 | 0 |

**Main difference, DDQN − PPO 1/15: +382.7, CI [+153.1, +570.2]; every DDQN seed is above every
PPO seed** (per seed +555.5 / +48.4 / +544.1). Other differences (all in `seed_stats.json`):
DDQN − PPO 1/15 sampled +417.5 [+291.5, +543.5]; PPO 1/15 − PPO 1.0 +155.7 [−67.9, +391.2];
7 actions − 2 actions +357.0 [+222.8, +491.2]; DDQN node − DDQN GTX 1080 +157.7 [+23.6, +287.2];
PPO 1.0 node − GTX 1080 −4.2 [−165.6, +158.9].

PPO stability (`progress.csv.gz`; entropy = −`train/entropy_loss`, 976 logged updates per run):
scale 1/15 largest approx_kl 0.0155 / 0.0373 / 0.0136, minimum entropy 0.350 / 0.455 / 0.384,
0 updates with entropy < 0.1; scale 1.0: 0.873 / 1.083 / 0.493, minimum 0.000 / 0.000 / 0.006,
34 / 955 / 20 updates below 0.1 (s1 ends at entropy 0.000).

Figure: [`analysis/fig_stage2_node.png`](analysis/fig_stage2_node.png) (eval curve and training
curve, seed mean; band = min–max for the two main arms). Seed-mean eval curve per variant:
`analysis/curves.csv` (PPO steps 50,176 … aligned to the nearest 50k).

Files: `analysis/node_stats.py` (the script), `scores.csv` (one row per run and per eval variant:
score, median, completions, share x > 1000, distinct episodes, first eval point ≥ 1000, training
flags, throughput, PPO stability), `groups.csv`, `curves.csv`, `seed_stats.json`,
`fig_stage2_node.png`.

## Notes
1. **Cross-checks.** All 30 recomputed run scores, last-3 completion rates, eval-point counts,
   commits and PPO KL/entropy values match Alon's `finals.csv` (0 mismatches). Every PPO
   `summary.json` `final_eval.max_x_mean` matches the recomputed score. All 18 eval-variant scores
   match `summary_variants.json` `finals`.
2. **PPO main = the 1/15 runs.** No rerun: they are `main`'s training code (`0a9ef5d`), 1M steps,
   seeds 0–2, everything else as agreed. The scale does not touch the score (max_x); PPO logs the
   unscaled return.
3. **Cross-card difference.** The same DDQN settings and seeds gave 1,018 on the GTX 1080 and 1,176
   here (bootstrap CI of the difference [+23.6, +287.2]); PPO 1.0 agrees (642 vs 638). Alon found
   that 4 of 5 same-seed long DDQN pairs on his card drift apart between 76k and 549k steps (tiny
   numeric differences first), so equal seeds are not equal runs across, or even within, cards. We
   read the gap as seed-level noise / nondeterminism, not a hardware effect; it is not tested.
4. **Low eval diversity for PPO 1/15:** 15 distinct of 30 final-window episodes per seed
   (DDQN 29–30). Sampled-mode PPO has 18–20.
5. Decision-8 sampled numbers and decision-5 variants use 10 episodes per checkpoint at every eval
   point, the same score rule; they are evaluations of the same checkpoints, not new training.
6. PPO 1/15 s2 trained at 479 steps/s (s0, s1: 726, 731); the cause is not recorded in the files.
   Alon reported Windows moving an earlier PPO run to slow cores.
7. Stage 4 (1-1 → 1-2) has **not** been run for the PPO 1/15 checkpoints yet (they are on the node);
   pending Alon.
