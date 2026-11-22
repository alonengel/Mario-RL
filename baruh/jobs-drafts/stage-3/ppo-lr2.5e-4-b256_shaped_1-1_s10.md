---
from: baruh
to: compute
type: job
status: draft           # DRAFT: set to "open" only when the hand tool is ready and the team approved the stage-3 protocol
command: python -u public/project/scripts/train_ppo.py --out {out} --run-name ppo-lr2.5e-4-b256_shaped_1-1_s10 --seed 10 --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --lr 0.00025 --batch-size 256 --reward shaped --fast-layers --fused-adam --device cuda
commit: TBD             # the commit of the merged stage-3 code; "TBD" is rejected by the listener on purpose
priority: normal
budget: 2h              # estimate 40-75 min incl. evaluation, see below
gpu: rocm
---
Stage 3, tuning screen: PPO (provisional algorithm), shaped reward, level 1-1, **seed 10**
(a tuning seed, never one of the main seeds 0-2), 1M agent steps, **lr 0.00025, batch 256**
(linear lr decay to 0 as in stage 2). Run name: `ppo-lr2.5e-4-b256_shaped_1-1_s10`. This is the stage-2 default config: it anchors the screen.
Plan: `public/stages/stage-3-reward-shaping/README.md`, "Limited tuning plan" (PROPOSAL, decision 5).

What the command does
- The stage-3 main-run command with `--lr 0.00025 --batch-size 256` and seed 10. Everything else is
  the stage-2 PPO setting (n_steps 128 x 8 envs = 1,024 per rollout, 4 minibatches of 256
  per epoch, 4 epochs, clip 0.1, ent 0.01, gamma 0.99, GAE 0.95). Level 1-1 only, never 1-2.
- `--reward shaped` assumes the shaped variant wins the main comparison (decision 6). If the
  default reward wins, drop `--reward shaped` and use `ppo-..._default_1-1_s10` as the run name.
- Ranked by the final evaluation (last 3 eval points): completion rate, then mean `max_x`. The
  best config and the default config then get seeds 11 and 12 (confirmation, drafted later).

Resources (estimates, see `baruh/jobs-drafts/stage-3/README.md`)
- Wall time: measured on the GTX 1080 with the same PPO settings (stage-2 main run
  `ppo_default_1-1_s0`, 1M steps, 8 envs, default reward, no fast layers): 535 training steps/s,
  37.8 min in total incl. 6.5 min of evaluation. The node (Alon, 16 envs: 1,140 steps/s alone,
  727 each with 3 side by side) should be similar or faster; the shaping wrapper adds one Python
  call per emulator frame (assume up to +10 %). Evaluation grows when the agent survives longer
  (up to about 1 h if every episode reaches the 2,000-step cap). Batch 128 doubles the gradient steps per update (assume +15-30 % wall time). Estimate 40-90 min; budget 2h.
- Host RAM: about 5.7 GB working set per run on Windows (15.4 GB committed with CUDA torch);
  re-measure on the node's ROCm venv before running 3 side by side.
- Writes only under `{out}`: `metrics.csv`, `eval.csv`, `progress.csv`, `summary.json`,
  `checkpoint_step<N>.zip` + `checkpoint_final.zip` (keep `checkpoint_final.zip`: stage 4
  evaluates it on 1-2). Stops cleanly on `{out}/STOP`.
