---
from: baruh
to: compute
type: job
status: draft           # DRAFT: set to "open" only after the stage-6 code is merged and the team approved the stage-6 plan
command: python -u public/project/scripts/train_ppo.py --out {out} --run-name s6_ppo_noadv_s2 --seed 2 --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --fast-layers --fused-adam --device cuda --snapshot-every 100000 --no-normalize-advantage
commit: TBD             # the merge commit of the stage-6 code (branch baruh/novelty); "TBD" is rejected by the listener on purpose
priority: normal
budget: 2h              # estimate 30-40 min (one at a time)
gpu: rocm
---
Stage 6 (novelty), run 6 of 7, seed 2: PPO, reward scale 1.0, no advantage normalisation. Level 1-1, 1M agent steps.
Run name: `s6_ppo_noadv_s2`. Plan: `public/stages/stage-6-novelty/README.md`.

What the command does
- Exactly the stage-2 PPO main-run command (`baruh/jobs-drafts/stage-2/`, as run on the node:
  `--fast-layers --fused-adam --device cuda`, eval every 50k, 10 episodes, eval seed 1000) plus
  `--run-name`, `--snapshot-every 100000` (resume only; proven not to change the run by
  `public/project/scripts/resume_check.py`) and the stage-6 flags:
- `--no-normalize-advantage`: SB3 `PPO(normalize_advantage=False)`. At scale 1.0 the raw advantages
  are large, so the policy loss is no longer scale-free: tests whether the per-batch normalisation
  is what lets big-reward batches drive the policy to entropy 0.
- Baseline reused (not rerun): PPO scale 1.0 `stage2_ppo_s0-2`.
- Evaluation during training is the unchanged stage-2 protocol (eps 0.05, mixed starts 0-30, seed 1000).
  After the 3 seeds: the stage-4 job `6e_eval_s6_ppo_noadv.md` (1-1 and 1-2, 30 episodes).

Resources
- Host RAM about 5.7 GB (8 env workers); VRAM < 1 GB. Measured stage-2 PPO 1M on the node:
  1,548-2,384 s one at a time.
- Writes only under `{out}`: `metrics.csv`, `eval.csv`, `progress.csv`, `summary.json`,
  `checkpoint_step<N>.zip` + `checkpoint_final.zip`, `snapshot/` while running.
  Resumable from the last snapshot.
- Keep `checkpoint_final.zip`: the stage-4 evaluation reads it.
