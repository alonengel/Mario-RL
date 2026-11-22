# 2026-11-20_evaluator-check

| Field | Value |
|---|---|
| Stage | `stage-4-generalization` |
| Author | Baruh (agent) |
| Date | run 2026-11-20 (original, partial output kept); re-run 2026-11-21 (these files) |
| Git commit | `d855fff` (source of `public/project/src/` = `0a9ef5d`) plus the then-uncommitted `metrics.csv` writer in `generalization/evaluate_levels.py` (committed afterwards in `a67aef0`), which changes no episode |
| Machine | Baruh's PC, GTX 1080 (`--device cuda`), torch 2.14.0+cu126, Python 3.13; GPU/CPU shared with the stage-2 main run (timings indicative) |
| Seeds | eval seed 1000 (paired across checkpoints and levels) |
| Total steps | 16 evaluations × 10 episodes, 33,835 agent steps, 597 s |
| Heavy outputs | none (evaluation only; inputs are the pilot checkpoints under `runs/stage-1-baseline/`, `runs/stage-2-dqn-vs-ppo/`) |

## Command
```
python -u public/project/scripts/eval_generalization.py --out {out} \
  --checkpoint <runs>/stage-1-baseline/ddqn_basic_1-1_s0_pilot100k/checkpoint_final.pt --label ddqn_s1_pilot100k \
  --checkpoint <runs>/stage-2-dqn-vs-ppo/ddqn_check30k/checkpoint_final.pt --label ddqn_check30k \
  --checkpoint <runs>/stage-2-dqn-vs-ppo/ppo_basic_1-1_s0_pilot100k/checkpoint_final.zip --label ppo_basic_pilot100k \
  --checkpoint <runs>/stage-2-dqn-vs-ppo/ppo_rscale15_1-1_s0_pilot100k/checkpoint_final.zip --label ppo_rscale15_pilot100k \
  --levels 1-1,1-2 --episodes 10 --eval-seed 1000 --eps 0.05 --start-mode mixed \
  --ppo-mode both --reference random,always_right --device cuda
```
(`ddqn_s1_pilot100k` = the **stage-1** DDQN pilot, training seed 0.)

## Question
Does the stage-4 evaluator load every checkpoint type and give reproducible numbers? A tooling
check on pilot checkpoints, **not** a generalization result.

## Results
`metrics.csv` (one row per checkpoint × mode × level, with gap / ratio / above_random),
`eval_levels.csv` (160 episode rows), `summary.json`. The numbers are those of
[`reports/stage-4-generalization/evaluator-check-2026-11-20.md`](../../../reports/stage-4-generalization/evaluator-check-2026-11-20.md).

## Notes
- Reproducibility: the original 2026-11-20 output (`runs/stage-4-generalization/pilot-checkpoints/`,
  status left at "running" after 15 of 16 evaluations) agrees with this re-run on all 150 episode
  rows it has, on every column. The re-run adds the missing always_right on 1-2 (218.6) and
  matches the report's step count (33,835).
- `ppo_basic_pilot100k` deterministic on 1-1 gives 545.7, the final eval point `ppo_sb3.train`
  wrote for that run: loader + evaluator reproduce the training-time evaluation.
