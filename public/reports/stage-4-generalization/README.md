# Stage 4 — Generalization 1-1 → 1-2: reports

Zero-shot evaluation of the stage-2/3 agents on 1-2 (protocol: [`../../stages/stage-4-generalization/README.md`](../../stages/stage-4-generalization/README.md)).

| File | What |
|---|---|
| [`main-node-2026-11-22.md`](main-node-2026-11-22.md) | **Main result**: the agreed stage-2 checkpoints on Alon's node (DDQN, PPO 1/15 top action + sampled, 7-action DDQN, fixed-action references) and the stage-3 shaped DDQN checkpoints (GTX 1080), all recomputed from `eval_levels.csv`. DDQN 1-2: 447.5 node vs 448.0 GTX; random 648.2; PPO top action = "always right + jump" on 1-2; every agent below random. Updated 2026-11-24 with the stage-3 shaped PPO 1/15 rows (node; 388.3 top action, 558.2 sampled on 1-2) |
| [`main-prelim-2026-11-21.md`](main-prelim-2026-11-21.md) | Earlier result: the 6 GTX 1080 stage-2 checkpoints (PPO at reward 1.0, now the decision-9 ablation) on 1-1 vs 1-2, 30 episodes each, both PPO modes, failure positions, best-on-1-1 checkpoints |
| [`evaluator-check-2026-11-20.md`](evaluator-check-2026-11-20.md) | Tooling check: the evaluator on the stage-1/2 **pilot** checkpoints (not results; pilots only) |

Videos of success/failure episodes stay off git (see `stages/stage-0-environment/ASSETS.md`).
