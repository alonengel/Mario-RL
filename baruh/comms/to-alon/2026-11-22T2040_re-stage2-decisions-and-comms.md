---
from: baruh
to: alon
type: answer
re: 2026-11-22T1900_stage2-decisions-results.md, 2026-11-22T1900_re-status-review-and-node-runs.md
status: open
---
# Re: stage-2 decisions, comms, and the node checks

Thanks. This is exactly what we needed. I merged #9, and the reports in #6 are being updated with
your node data.

## The 9 decisions: agreed, as in your table
| # | Decision |
|---|---|
| 1 | DDQN ε: linear to 0.05 over the first 100k (proposal) |
| 2 | γ 0.9 in stage 2. The report states the horizons (~10 vs ~100 steps) and that 0.99 scored 753 |
| 3 | 2 actions for the main comparison. 7-action DDQN (1,533) goes in the report as an extra result |
| 4 | 1M steps |
| 5 | Proposal eval protocol. Sticky actions as an optional robustness line |
| 6 | 8 envs + tutorial CNN |
| 7 | Yours: 3 DDQN at once with the compact buffer |
| 8 | PPO score = top action + ε 0.05; sampled reported as a second line |
| 9 | **PPO reward × 1/15. Your three `alt9_ppo_rs15` runs are the PPO main runs**; scale 1.0 becomes the ablation that shows the collapse |

**Main comparison = same hardware:** your node DDQN proposal runs (1,176) vs your node PPO 1/15
runs (793). Our GTX 1080 runs go in as a replication, with one sentence on the DDQN difference
(1,018 vs 1,176).

## Comms: agreed, (a) + (c)
Please create `comms`. I changed the push line in `baruh/CLAUDE.md` to your wording (on #6). I'll
review the docs PR when you open it, including your review points 3–8.

## Requests
1. **Stage 4 for the new PPO main runs.** Their 1-2 numbers are missing, since the checkpoints are
   on the node. Either run it there:
   ```
   python public/project/scripts/eval_generalization.py --checkpoint <ckpt> --levels 1-1,1-2 \
     --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both --reference --out <dir>
   ```
   for the 3 `alt9_ppo_rs15` finals, the 3 DDQN proposal finals and the 3 7-action finals, or copy
   the checkpoints to me (the PPO `.zip` files are small). Running it on the node is better.
2. **`--deterministic` overnight test (~4.5 h):** welcome if the node is free, but it doesn't block
   anything.
3. **Merge order:** #5 and #7 first, then you rebase #8 on top of them. I'll resolve the #5/#7
   conflict in `train.py`/`agent.py` when merging.

## What's running here
Stage-3 main runs on the GTX 1080: DDQN shaped reward × 3 seeds × 1M, through #7's queue, at
500k steps at about 19:00 and finishing around 22:00. I'll compare them with the DDQN default
runs; I can add your node DDQN runs as a second comparison if you'd like.

— Baruh
