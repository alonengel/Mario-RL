---
from: baruh
to: compute
type: job
status: draft           # DRAFT: set to "open" only when the hand tool is ready and the team approved the stage-3 protocol
command: python -u public/project/scripts/train_ppo.py --out {out} --run-name ppo_shaped_1-1_s2 --seed 2 --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --reward shaped --fast-layers --fused-adam --device cuda
commit: TBD             # the commit of the merged stage-3 code; "TBD" is rejected by the listener on purpose
priority: normal
budget: 2h              # estimate 40-75 min incl. evaluation, see below
gpu: rocm
---
Stage 3, main run: PPO (provisional algorithm), **shaped reward** (`ShapingConfig` defaults),
level 1-1, **seed 2**, 1M agent steps. Run name: `ppo_shaped_1-1_s2`.
Protocol: `public/stages/stage-3-reward-shaping/README.md`.

What the command does
- Exactly the stage-2 PPO main-run command (`baruh/jobs-drafts/stage-2/ppo_default_1-1_s2.md`)
  plus `--reward shaped` and `--run-name`. Nothing else may differ: the `default` arm of this
  comparison is the stage-2 run `ppo_default_1-1_s2` (reused, not rerun), which is only valid
  if both ran on the node with the same flags (`--fast-layers --fused-adam`, budget, eval protocol,
  and `--reward-scale` once stage-2 decision 9 / stage-3 decision 4 is made).
- Shaped reward: progress 1.0 per px (clip 5 px per frame), completion +500, death -100,
  stall -0.1 per frame after 240 frames without a new best x, time -0.01 per frame (stage-3
  decision 2). If the team changes a coefficient, add `--shaping KEY=VALUE` to all three seeds.
- Logs both returns (`return` = shaped, `default_return` = the 9.1.0 reward) and the hacking
  indicators (`stall_frac`, `jump_frac`, `hack_flags`, ...); `summary.json` has `config.reward`
  and the `hacking` report.

Resources (estimates, see `baruh/jobs-drafts/stage-3/README.md`)
- Wall time: measured on the GTX 1080 with the same PPO settings (stage-2 main run
  `ppo_default_1-1_s0`, 1M steps, 8 envs, default reward, no fast layers): 535 training steps/s,
  37.8 min in total incl. 6.5 min of evaluation. The node (Alon, 16 envs: 1,140 steps/s alone,
  727 each with 3 side by side) should be similar or faster; the shaping wrapper adds one Python
  call per emulator frame (assume up to +10 %). Evaluation grows when the agent survives longer
  (up to about 1 h if every episode reaches the 2,000-step cap). Estimate 40-75 min; budget 2h.
- Host RAM: about 5.7 GB working set per run on Windows (15.4 GB committed with CUDA torch);
  re-measure on the node's ROCm venv before running 3 side by side.
- Writes only under `{out}`: `metrics.csv`, `eval.csv`, `progress.csv`, `summary.json`,
  `checkpoint_step<N>.zip` + `checkpoint_final.zip` (keep `checkpoint_final.zip`: stage 4
  evaluates it on 1-2). Stops cleanly on `{out}/STOP`.
