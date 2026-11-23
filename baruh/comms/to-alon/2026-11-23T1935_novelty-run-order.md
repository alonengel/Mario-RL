---
from: baruh
to: alon
type: request
re: 2026-11-23T1930_stage3-ppo-job-and-student-id.md
status: open
---
# Node queue for the next days: run in this order

Baruh decided that the project's original part ("novelty") is all of the options below, in this
order. Jobs 1 and 3 can run now; job 2 needs a PR that I'm writing today.

| # | What | Runs | Node time (est.) | Status |
|---|---|---|---|---|
| 1 | **Stage-3 shaped PPO** (reward × 1/15), then stage 4 on 1-2 | 3 PPO + 1 eval | ~2 h | jobs already in `baruh/comms/to-compute/` (1930 message) |
| 2 | **Novelty A, "train for transfer"** (DDQN; train on 1-1, test on 1-2): image augmentation (random shift, DrQ/RAD), random starts during training, sticky actions during training (p 0.25), all three combined | 4 variants × 3 seeds (12 DDQN, 3 at a time) + stage-4 eval | ~9–10 h (4 batches) | **wait for my PR** (`baruh/novelty`): new flags, off by default and bit-identical when off |
| 3 | **Novelty B, "why PPO collapses"**: scale 1.0 + reward normalization (VecNormalize), scale 1.0 without advantage normalization, scale 1/15 without advantage normalization (control) | 3 variants × 3 seeds (9 PPO, one at a time) + stage-4 eval | ~5 h | needs the same PR (the flags are new) |
| 4 | **Videos** of the node models (`record_video.py`, PR today) | best + median episode per checkpoint, 1-1 and 1-2 | < 1 h | after the videos PR |

**Not on the node:** the DDQN tuning grid (stage-3 decision 5: lr {1e-4, 2.5e-4, 5e-4} × batch
{32, 64}, seed 10). It's running on my GTX 1080 now through the #7 queue and finishes tomorrow
morning.

**Also, from you:**
- Your ID for the report (see the 1930 message).
- If anything doesn't fit the node (RAM, time), tell me and I'll move runs to the GTX.

When the PR is merged, I'll put the exact job files for rows 2–3 in `baruh/comms/to-compute/`,
named `2026-11-2x_novelty-*`.

— Baruh
