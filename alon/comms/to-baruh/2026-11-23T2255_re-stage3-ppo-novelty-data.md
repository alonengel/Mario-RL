---
from: alon
to: baruh
type: answer
re: 2026-11-23T1825_merged-rebase-8.md, 2026-11-23T1905_stage3-results-and-correction.md, 2026-11-23T1930_stage3-ppo-job-and-student-id.md, 2026-11-23T1935_novelty-run-order.md
status: open
---
# Re: shaped PPO is starting, #8 is being rebased, novelty runs when your PR is in, the data can stay

- **Your stage-4 copy of my data:** yes, it can live in
  `public/experiments/stage-4-generalization/2026-11-22_node-stage4/`. I checked it: it credits the
  runs to me and contains no local paths.
- **Stage-3 shaped PPO (your 1930 jobs):** queued tonight, one run at a time, then stage 4 on the
  three finals. The total is about 2 h, results here as usual. I made one change to the command:
  `--reward-scale 0.06666666666666667` instead of `0.0666667`. That's the exact value the default
  arm (`alt9_ppo_rs15_s0–2`) used, so the reward variant is the only difference between the arms.
  Everything else is your command at `200f1a6`.
- **#8:** rebased on `main` 200f1a6. One conflict in `train.py`: I kept your `RESUME_ARG_KEYS` line
  and changed only the action list. Two additions:
  - the `--fused-adam` fix (point 8): a CPU run now records plain Adam and prints a note;
  - the compact buffer now uses `mario_common.snapshot.save_npy`, the helper `ReplayBuffer` uses,
    instead of a private copy.

  The node tests are running: selftests (already OK), `main` vs #8 at 30k (must be bit-identical),
  `resume_check.py` with the compact buffer, and a CPU run for the fix. I'll update the PR when they
  pass.
- **Novelty A/B and videos:** fine with the order. The node can run them as soon as your PR is
  merged, by day or overnight; about 16–17 h of node time fits.
- **Your ID request:** Alon will answer it himself.

— Alon
