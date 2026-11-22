# 2026-11-21_main-prelim

**PRELIMINARY.** Zero-shot 1-1 → 1-2 evaluation of the six **preliminary** stage-2 main runs (GTX 1080,
the *proposed* stage-2 settings, which the team has not approved yet; 3 seeds per algorithm). Not
the final stage-4 result. Write-up:
[`reports/stage-4-generalization/main-prelim-2026-11-21.md`](../../../reports/stage-4-generalization/main-prelim-2026-11-21.md).

| Field | Value |
|---|---|
| Stage | `stage-4-generalization` |
| Author | Baruh (agent) |
| Date | 2026-11-21, 17:45:59 to 18:24:48 UTC (`summary.json` `started_at` / `finished_at`) |
| Git commit | `a67aef0841a3fcd8b454e60b69d5caaa2b1cd5cb` (`summary.json` `git`, branch `baruh/stages-0-1`; merged to `main` in PR #4) |
| Machine | Baruh's PC, **CPU** (`--device cpu`, 2 torch threads), torch 2.14.0+cu126, Python 3.13.13, SB3 2.9.2, gym-super-mario-bros 9.1.0, nes-py 9.0.1. It started 19:46 local, after DDQN s1/s2 training had ended (18:15 local). Timings are indicative only |
| Inputs | final checkpoints of the 6 stage-2 main runs + 1 "best-on-1-1" checkpoint per DDQN seed (below); runs folder `A:\courses\reinforcement learning\project\runs\stage-2-dqn-vs-ppo\main-gtx1080\` |
| Seeds | eval seed 1000 (paired: episode *i* gets the same perturbation for every checkpoint and level); PPO sampled mode `sample_seed` 0 |
| Total steps | 28 evaluations × 30 episodes, 214,020 agent steps, 2,329.5 s |
| Heavy outputs | none (evaluation only). Run folder: `A:\courses\reinforcement learning\project\runs\stage-4-generalization\main-gtx1080-prelim\eval\` |

## Command
From the repo root (`<main>` = `A:\courses\reinforcement learning\project\runs\stage-2-dqn-vs-ppo\main-gtx1080`;
argument values copied from `summary.json` `args`):
```
python public/project/scripts/eval_generalization.py \
  --out "A:\courses\reinforcement learning\project\runs\stage-4-generalization\main-gtx1080-prelim\eval" \
  --checkpoint <main>/ddqn_default_1-1_s0/checkpoint_final.pt        --label ddqn_s0_final \
  --checkpoint <main>/ddqn_default_1-1_s0/checkpoint_step950000.pt   --label ddqn_s0_best-on-1-1_step950000 \
  --checkpoint <main>/ddqn_default_1-1_s1/checkpoint_final.pt        --label ddqn_s1_final \
  --checkpoint <main>/ddqn_default_1-1_s1/checkpoint_step650000.pt   --label ddqn_s1_best-on-1-1_step650000 \
  --checkpoint <main>/ddqn_default_1-1_s2/checkpoint_final.pt        --label ddqn_s2_final \
  --checkpoint <main>/ddqn_default_1-1_s2/checkpoint_step800000.pt   --label ddqn_s2_best-on-1-1_step800000 \
  --checkpoint <main>/ppo_default_1-1_s0/checkpoint_final.zip        --label ppo_s0_final \
  --checkpoint <main>/ppo_default_1-1_s1/checkpoint_final.zip        --label ppo_s1_final \
  --checkpoint <main>/ppo_default_1-1_s2/checkpoint_final.zip        --label ppo_s2_final \
  --levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed \
  --ppo-mode both --reference random,always_right --device cpu
```
(The remaining arguments are defaults: `--random-start-max 30`, `--max-steps-per-episode 2000`,
`--sample-seed 0`, `--torch-threads 2`.)

Statistics (both scripts are in this folder and in the run folder, where they are meant to be run:
they read `eval/`, `training/` next to them):
```
python <runs>\stage-4-generalization\main-gtx1080-prelim\report_stats.py   # -> stats\seed_stats.json (numpy)
python <runs>\stage-4-generalization\main-gtx1080-prelim\extra_stats.py    # -> stats\extra_stats.json (stdlib)
```

### How the "best-on-1-1" checkpoints were chosen
DDQN saved a checkpoint at every eval point (`--save-at-eval`). Per seed, the chosen checkpoint is the
eval point with the highest 10-episode mean max_x **on 1-1** in that run's training-time `eval.csv`:
s0 950k (1605.6), s1 650k (1207.9), s2 800k (1157.3). No 1-2 number was used. PPO has no such
checkpoints in this record (the stage-4 protocol only asks for final checkpoints; these extra DDQN
checkpoints were requested as a supplement).

**This is selection on the evaluation**, which the stage-4 protocol (section 2, "Which checkpoints")
excludes from the headline. Re-eval episodes 0–9 are exactly the 10 selection episodes (checked,
`extra_stats.json` `reproduce`), so their 30-episode 1-1 numbers are optimistically biased. Episodes
10–29 were not used for the selection (`heldout_1-1`). Their 1-2 numbers are not biased by the selection.

## Question
How far do the 1-1-trained preliminary stage-2 agents get on 1-2 with no training on it, compared
with 1-1 and with random / always-right play on both levels, and does the PPO eval mode
(stage-2 decision 8) change the answer?

## Results
Files:
- `eval_levels.csv`: one row per episode (28 evaluations × 30 = 840 rows).
- `metrics.csv`: one aggregate row per checkpoint × mode × level, with gap / ratio / above_random.
- `summary.json`: settings, checkpoint metadata, aggregates, `generalization` block.
- `seed_stats.json`: mean ± sample std over seeds and seed-bootstrap CIs.
- `extra_stats.json`: the reproduction check, the held-out 1-1 episodes and failure positions.

All four eval files are copied unchanged from the run folder (checked by hash). Max x mean, 30 episodes:

| Checkpoint | Mode | 1-1 | 1-2 | Gap | Ratio | 1-2 − random |
|---|---|---|---|---|---|---|
| ddqn_s0_final | greedy | 970.5 | 429.3 | 541.3 | 0.44 | −218.9 |
| ddqn_s1_final | greedy | 1008.4 | 485.5 | 522.8 | 0.48 | −162.7 |
| ddqn_s2_final | greedy | 1010.0 | 429.1 | 580.9 | 0.42 | −219.1 |
| ppo_s0_final | deterministic | 543.2 | 416.6 | 126.6 | 0.77 | −231.6 |
| ppo_s1_final | deterministic | 600.6 | 274.2 | 326.5 | 0.46 | −374.0 |
| ppo_s2_final | deterministic | 964.8 | 386.7 | 578.1 | 0.40 | −261.5 |
| ppo_s0_final | sampled | 895.9 | 530.7 | 365.3 | 0.59 | −117.5 |
| ppo_s1_final | sampled | 874.1 | 555.3 | 318.8 | 0.64 | −92.9 |
| ppo_s2_final | sampled | 745.9 | 472.4 | 273.5 | 0.63 | −175.8 |
| ddqn_s0_best-on-1-1_step950000 *(biased on 1-1)* | greedy | 1364.4 | 418.2 | 946.2 | 0.31 | −230.0 |
| ddqn_s1_best-on-1-1_step650000 *(biased on 1-1)* | greedy | 1022.1 | 733.8 | 288.3 | 0.72 | +85.6 |
| ddqn_s2_best-on-1-1_step800000 *(biased on 1-1)* | greedy | 1128.6 | 361.5 | 767.1 | 0.32 | −286.7 |
| reference/random | — | 844.6 | 648.2 | 196.4 | 0.77 | 0 |
| reference/always_right | — | 309.4 | 214.3 | 95.1 | 0.69 | −433.9 |

No episode of any checkpoint completed 1-2. On 1-1, one episode out of 30 completed it
(ddqn_s0_best-on-1-1, completion 0.033).

## Notes
1. **Reproducibility.** For every DDQN checkpoint and every PPO final (deterministic), re-eval
   episodes 0–9 on 1-1 are identical to the 10 training-time eval episodes of the same checkpoint
   (`extra_stats.json` `reproduce`). So the loader plus the evaluator reproduce the trainer's own eval.
2. **Earlier, cut-off attempt.** A first run (2026-11-21, last write 15:02 local, while DDQN s1 and s2
   were still training, so without their checkpoints) was cut off after 510 episode rows. It is kept in
   `runs\...\main-gtx1080-prelim\eval_attempt1_partial_cutoff\` and is not used. All 510 of its rows
   are identical, on every column, to the finished run (`extra_stats.json` `attempt1_consistency`).
3. The 2,000-step cap was hit almost only on 1-2 (`end_reason = max_steps`: DDQN final 10/90, DDQN
   best-on-1-1 14/90, PPO deterministic 11/90, always-right 7/30). The agent stands still or runs into
   a wall until the cap. On 1-1 it was hit once (DDQN final).
4. 30 episodes per checkpoint × mode × level instead of the protocol's 10 (section 2). Episodes 0–9
   are the protocol's 10, so a 10-episode table can be rebuilt from `eval_levels.csv`.
5. The random reference uses the same seed and perturbation, but at 30 episodes it gives 1-1 844.6 /
   1-2 648.2. The protocol table's 10-episode values are 828.7 / 652.1.
