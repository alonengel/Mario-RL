# Stage-4 evaluator check on the pilot checkpoints (2026-11-20)

**Tooling check, not a result.** The inputs are the stage-1/2 **pilot** checkpoints (≤ 100k steps).
All of them are still at or below the random floor on 1-1, so none of these numbers says anything
about generalization; they only show that the evaluator loads every checkpoint type and gives
sensible, reproducible numbers. The real stage-4 run uses the stage-2 main runs' final checkpoints.

| Field | Value |
|---|---|
| Code | `public/project/scripts/eval_generalization.py` (branch `baruh/stages-0-1`; committed in `0a9ef5d`; the `metrics.csv` writer used by the re-run was committed in `a67aef0` and changes no episode) |
| Machine | Baruh's PC, GTX 1080 (`--device cuda`), torch 2.14.0+cu126, CPU shared with a concurrent stage-3 workflow (timings indicative) |
| Protocol | levels 1-1,1-2; 10 episodes; eval seed 1000; eps 0.05; mixed starts 0–30; cap 2,000; `--ppo-mode both`; references random, always_right |
| Cost | 16 evaluations, 33,835 agent steps; 316 s in the original run (≈ 107 steps/s), 597 s in the 2026-11-21 re-run (GPU shared with the stage-2 main run) |
| Outputs | the first run's output is partial (15 of 16 evaluations, off git under `runs/stage-4-generalization/pilot-checkpoints/`); re-run on 2026-11-21 with the same command gave every number below exactly: record [`experiments/stage-4-generalization/2026-11-20_evaluator-check/`](../../experiments/stage-4-generalization/2026-11-20_evaluator-check/README.md) (`eval_levels.csv`, `metrics.csv`, `summary.json`) |

## Consistency check
`ppo_basic_1-1_s0_pilot100k/checkpoint_final.zip`, deterministic, 1-1: **mean max_x 545.7**, exactly
the final eval point that `ppo_sb3.train` itself wrote for this run (stage-2 README). So the loader
plus evaluator reproduces the training-time evaluation exactly.

## Numbers (max_x mean over 10 episodes; no flag anywhere)
| Checkpoint | Mode | 1-1 | 1-2 | gap | ratio |
|---|---|---|---|---|---|
| `ddqn_basic_1-1_s0_pilot100k` (stage 1, 100k) | greedy | 796.0 | 617.0 | 179.0 | 0.78 |
| `ddqn_check30k` (stage 2, 30k) | greedy | 744.0 | 347.2 | 396.8 | 0.47 |
| `ppo_basic_1-1_s0_pilot100k` | deterministic | 545.7 | 414.5 | 131.2 | 0.76 |
| `ppo_basic_1-1_s0_pilot100k` | sampled | 610.7 | 544.3 | 66.4 | 0.89 |
| `ppo_rscale15_1-1_s0_pilot100k` | deterministic | 544.5 | 414.5 | 130.0 | 0.76 |
| `ppo_rscale15_1-1_s0_pilot100k` | sampled | 768.4 | 568.9 | 199.5 | 0.74 |
| random (reference) | — | 828.7 | 652.1 | 176.6 | 0.79 |
| always_right (reference) | — | 336.8 | 218.6 | 118.2 | 0.65 |

What this shows about the tooling and the level (not about the agents):
- **On 1-2 the random floor is lower too** (652 vs 829 with the eval protocol), so even chance play
  loses ≈ 20 %. A raw gap must be read against the reference gap; `summary.json` also gives
  `above_random` per row.
- **1-2's first Goomba pair is at x ≈ 180** (always-right dies there, 24 steps): a median max_x of
  178.5 means "died at the first enemies". Both deterministic PPO pilots have exactly that median.
- Sampled PPO is again above deterministic PPO on both levels (stage-2 decision 8), so the stage-4
  run keeps `--ppo-mode both`.
- Every evaluation had 10 distinct episodes but one (always_right on 1-2: 9).
