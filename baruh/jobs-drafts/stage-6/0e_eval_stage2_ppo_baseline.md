---
from: baruh
to: compute
type: job
status: draft           # DRAFT: the stage-4 numbers of the reused PPO scale-1.0 baseline (needed for runs 5 and 6)
command: python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint {runs}/stage2_ppo_s0 --label stage2_ppo_s0 --checkpoint {runs}/stage2_ppo_s1 --label stage2_ppo_s1 --checkpoint {runs}/stage2_ppo_s2 --label stage2_ppo_s2 --levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both --reference random --device cuda
commit: TBD             # any commit with public/project/src/generalization/ (main or the merged stage-6 commit)
priority: normal
budget: 2h              # estimate 10-30 min
gpu: rocm
---
Stage 4 protocol on the stage-2 PPO scale-1.0 runs `stage2_ppo_s0-2` (the decision-9 ablation,
node, `alon/compute/results/to-baruh/2026-11-21_stage2-ppo-1M/`). They are the reused baseline of
stage-6 runs 5 (`--normalize-reward`) and 6 (`--no-normalize-advantage`), and have no 1-2 numbers yet.
Plan: `public/stages/stage-6-novelty/README.md`. Can run at any time (the checkpoints exist).

What the command does
- Loads each run folder's `checkpoint_final.zip` (PPO deterministic AND seeded-sampled), 30 episodes
  on 1-1 and 30 on 1-2 with the stage-2 evaluator (eps 0.05, mixed random starts 0-30, eval seed
  1000, 2,000-step cap), plus random play. The node's stage-4 flags (`2026-11-22_node-stage4`).
- `{runs}` is a placeholder for the folders as the node exposes them (stage-4 node jobs used
  `<run>\out\checkpoint_final.zip`). Writes only under `{out}`. STOP-aware.

Resources
- 3 checkpoints x 2 modes x 2 levels x 30 episodes + random: 10-30 min, RAM < 2 GB.
