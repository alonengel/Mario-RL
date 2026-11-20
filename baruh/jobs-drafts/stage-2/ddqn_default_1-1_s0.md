---
from: baruh
to: compute
type: job
status: draft           # DRAFT: set to "open" only when the hand tool is ready and the team approved the protocol
command: python -u public/project/scripts/train_baseline_ddqn.py --out {out} --seed 0 --total-steps 1000000 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fast-layers --fused-adam --device cuda --print-every 50
commit: TBD             # the commit of the merged stage-2 code; "TBD" is rejected by the listener on purpose
priority: normal
budget: 6h              # the maximum. Estimate 2-4.5 h, see below
gpu: rocm
---
Stage 2, main run: Double DQN (tutorial port), default reward, level 1-1, **seed 0**, 1M agent steps.
Run name: `ddqn_default_1-1_s0`. Protocol: `public/stages/stage-2-dqn-vs-ppo/README.md`.

What the command does
- Tutorial hyperparameters (lr 2.5e-4, gamma 0.9, batch 32, buffer 100k uint8, burn-in 10k,
  learn every 3, target sync every 10k), 2 actions `[[right], [right, A]]`.
- Epsilon: linear 1.0 -> 0.05 over the first 100k steps (10%), then 0.05 (PROPOSAL, decision 1).
- Evaluation: once after burn-in (10k), every 50k and at the end = 21 points x 10 episodes, greedy
  online net + eps 0.05 + "mixed" random starts 0-30, eval seed 1000 (PROPOSAL, decision 5).
- `--fast-layers --fused-adam`: AMD-friendly BlockConv + fused Adam (same algorithm, Alon's findings).
  `--device cuda` fails loudly instead of silently training on the CPU if the GPU is missing.
- Writes only under `{out}`: `metrics.csv` (one row per training episode), `eval.csv`
  (train_step + one row per eval episode), `summary.json` (rewritten atomically after every eval
  point and at the end; final score under `eval.final`), `checkpoint_step<N>.pt` at every eval
  point + `checkpoint_final.pt` (about 26 MB each, about 0.57 GB in total). Stops cleanly on `{out}/STOP`.

Resources (estimates, see `baruh/jobs-drafts/stage-2/README.md`)
- Host RAM about 5.6 GB peak (stage 1, replay buffer full), VRAM well under 1 GB.
- Wall time: GTX 1080 measured 80-89 training steps/s (stage-1 pilot, stage-2 30k check) -> 1M in 3.1-3.5 h plus evaluation.
  The node is expected to be faster (estimate 100-150 steps/s -> about 2-3 h). Evaluation adds
  about 5-60 min. Fits 6h above about 50 training steps/s. DQN jobs run one at a time on the node
  (current rule), which is the safe setting for this budget.
- Not resumable: a node shut-down restarts the run from step 0 (the replay buffer is not saved).
