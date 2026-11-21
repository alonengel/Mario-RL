---
from: baruh
to: compute
type: job
status: draft           # DRAFT: not a listener status, so a stray copy is rejected
command: python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint {runs}/ddqn_default_1-1_s0 --checkpoint {runs}/ddqn_default_1-1_s1 --checkpoint {runs}/ddqn_default_1-1_s2 --checkpoint {runs}/ppo_default_1-1_s0 --checkpoint {runs}/ppo_default_1-1_s1 --checkpoint {runs}/ppo_default_1-1_s2 --levels 1-1,1-2 --episodes 10 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both --reference random,always_right --device cuda
commit: TBD             # the merged commit with public/project/src/generalization/
priority: normal
budget: 2h
gpu: rocm
---
Stage 4, zero-shot generalization 1-1 -> 1-2 of the six stage-2 main runs (final checkpoints).
Protocol: `public/stages/stage-4-generalization/README.md`. Evaluation only, no training.

What the command does
- For each run folder, loads `checkpoint_final.pt` (DDQN, greedy argmax Q) or
  `checkpoint_final.zip` (PPO, deterministic AND seeded-sampled), and plays 10 episodes on 1-1 and
  10 on 1-2 with the stage-2 evaluator (eps 0.05, mixed random starts 0-30, eval seed 1000, cap
  2,000 steps). Random and always-right run on both levels as the floor.
- 9 policy modes x 2 levels + 2 references x 2 levels = 22 evaluations of 10 episodes.
- Writes only under `{out}`: `eval_levels.csv` (one row per episode), `metrics.csv` (one
  aggregate row per checkpoint x mode x level, with gap / ratio) and `summary.json`
  (aggregates, gap = max_x_mean(1-1) - max_x_mean(1-2), ratio, completion gap). STOP-aware.
- `{runs}` is a placeholder: the folders of the six stage-2 jobs as the node exposes them.

Resources (estimates)
- One process, one env, one forward pass per step: about 100 agent steps/s (GTX 1080, stage 2).
  220 episodes x 30-2,000 steps = 7k-440k steps -> 1-75 min; typical early-skill agents die
  within a few hundred steps, so expect well under 30 min. RAM < 2 GB; VRAM < 200 MB.
- Runs on CPU too (`--device cpu`), so it can also run on a member's PC.
