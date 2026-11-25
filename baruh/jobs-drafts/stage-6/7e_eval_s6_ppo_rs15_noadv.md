---
from: baruh
to: compute
type: job
status: draft           # DRAFT: send only after the three s6_ppo_rs15_noadv_s0-2 runs finished
command: python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint {runs}/s6_ppo_rs15_noadv_s0 --label s6_ppo_rs15_noadv_s0 --checkpoint {runs}/s6_ppo_rs15_noadv_s1 --label s6_ppo_rs15_noadv_s1 --checkpoint {runs}/s6_ppo_rs15_noadv_s2 --label s6_ppo_rs15_noadv_s2 --levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both --reference random --device cuda
commit: TBD             # the same merged stage-6 commit as the training runs
priority: normal
budget: 2h              # estimate 10-40 min
gpu: rocm
---
Stage 4 protocol on the stage-6 group 7 (`s6_ppo_rs15_noadv_s0-2`, PPO, reward scale 1/15, no advantage normalisation (control)): zero-shot 1-1 -> 1-2.
Plan: `public/stages/stage-6-novelty/README.md`; protocol: `public/stages/stage-4-generalization/README.md`.

What the command does
- Loads each run folder's `checkpoint_final.*` (PPO deterministic AND seeded-sampled) and plays 30 episodes
  on 1-1 and 30 on 1-2 with the stage-2 evaluator (eps 0.05, mixed random starts 0-30, eval seed 1000,
  2,000-step cap), plus random play on both levels as the floor. The same flags as the node's
  stage-4 jobs (`public/experiments/stage-4-generalization/2026-11-22_node-stage4/`), so the numbers
  are comparable with the reused baselines. No augmentation, sticky actions or normalisation in evaluation.
- `{runs}` is a placeholder: the folders of the three training jobs as the node exposes them
  (stage-4 node jobs used `<run>\out\checkpoint_final.*`).
- Writes only under `{out}`: `eval_levels.csv`, `metrics.csv`, `summary.json`. STOP-aware.

Resources
- One env, one forward pass per step: 3 checkpoints x 2 mode(s) x 2 levels x 30 episodes + random;
  typical episodes are a few hundred steps -> 10-40 min. RAM < 2 GB.
