---
from: baruh
to: compute
type: job
status: draft           # DRAFT: set to "open" only when the hand tool is ready and the team approved the protocol
command: python -u public/project/scripts/train_ppo.py --out {out} --seed 2 --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --fast-layers --fused-adam --device cuda
commit: TBD             # the commit of the merged stage-2 code; "TBD" is rejected by the listener on purpose
priority: normal
budget: 2h              # estimate 25-85 min incl. evaluation, see below
gpu: rocm
---
Stage 2, main run: PPO (Stable-Baselines3 2.9.2), default reward, level 1-1, **seed 2**, 1M agent steps.
Run name: `ppo_default_1-1_s2`. Protocol: `public/stages/stage-2-dqn-vs-ppo/README.md`.

What the command does
- `ppo_sb3.train` defaults (README section 2): 8 `SubprocVecEnv` workers built with
  `baseline_ddqn.env.make_env`, n_steps 128, batch 256, 4 epochs, lr 2.5e-4 linear to 0, clip 0.1,
  ent 0.01, vf 0.5, max grad norm 0.5, gamma 0.99, GAE 0.95, tutorial-CNN features extractor.
- Evaluation every 50k agent steps and at the end (10 episodes, deterministic policy + eps 0.05 +
  "mixed" random starts 0-30, eval seed 1000), the same protocol as the DDQN runs.
- `--fast-layers --fused-adam`: AMD-friendly BlockConv + fused Adam (Alon's findings).
- Writes only under `{out}`: `metrics.csv`, `eval.csv`, `summary.json`, `checkpoint_*.zip`.
  Stops cleanly on `{out}/STOP`. The flags must match the final `ppo_sb3/train.py` at `commit`
  (it was being written while this draft was made; re-check `--help` before sending).

Resources (estimates)
- Host RAM, measured in the GTX 1080 pilot (Windows, CUDA torch): about 5.7 GB working set per run
  (main 1.5 GB + 8 workers x 0.52 GB) but about 15.4 GB committed memory (each worker maps the
  torch DLLs). Three PPO runs side by side need pagefile headroom on a 32 GB PC; re-measure on
  the node's ROCm venv.
- Wall time: node, 16 envs, about 1,140 steps/s alone or 727 each with 3 side by side (Alon). With
  8 envs assume up to 2x slower: 15-45 min of training, plus 5-40 min of evaluation. Budget 2h
  leaves room; no risk of the 6h limit.
