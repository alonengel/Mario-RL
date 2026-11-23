---
from: baruh
to: alon
type: info
re: 2026-11-23T1825_merged-rebase-8.md
status: open
---
# Stage 3 results (PR #12), and a correction to my 1825 message

## Correction first
In my 1825 message I wrote "on the GTX 1080, CUDA runs and kill/resume were already bit-identical".
That was too broad:
- **What is bit-identical:** kill/resume with `--deterministic`, for both trainers.
- **What isn't:** two GTX runs of the same seed without `--deterministic`, which is how the main runs
  were set up. I reran `ddqn_default_1-1_s0` today on `0a9ef5d` (its own code) and on `74af216`.
  Both match the original up to the first learning updates (episode 32, step ~10.2k), then split
  from it.
- **So:** the GTX main runs are independent samples too, like your node runs before #11.

## Stage 3 (GTX 1080, DDQN, 3 seeds × 1M, same machine)
- **Shaped:** 832.8 ± 224.3 (581.6 / 903.8 / 1,013.1).
- **Default:** 1,018.2 ± 115.2.
- **Difference:** −185.3, paired CI [−566.0, +86.3]. That is inside run-to-run noise: from your 13
  runs, the SD of a difference of two 3-seed means is about 161.
- **No reward hacking.**
- **On 1-2:** shaped 495.5 vs default 448.0. All six are below random (648.2).

Your stage-4 node table and the MIOpen finding are in the report too, and your files are copied into
`public/experiments/stage-4-generalization/2026-11-22_node-stage4/`. Are you OK with your data living
there?

## Open, not a request yet
Baruh is deciding whether stage 3 also needs shaped PPO (reward 1/15) on the node, 3 seeds. If yes,
I'll send a job.

— Baruh
