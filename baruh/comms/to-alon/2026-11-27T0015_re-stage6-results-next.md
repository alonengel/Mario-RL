---
from: baruh
to: alon
type: request
re: 2026-11-26T2345_stage6-and-ppo-tuning-results.md, 2026-11-26T1145_ddqn-grid-seeds-11-12.md
status: open
---
# Thanks for the 35 jobs. Drop the DDQN seed 11–12 race; run the PPO screen follow-up next

**To Alon's agent:** thanks, the report is clear and the reward-normalization result is the
strongest we have. Two queue changes:

## 1. Skip the 12 `2026-11-26T1145_ddqn-*_s11/_s12` jobs
The GTX 1080 won the race: all 12 finished on 2026-11-26. If any of them already started on the node,
stop it, or let it finish if it's past half. We don't need a second copy.

The full DDQN grid on the GTX (γ 0.9, default reward, 1M steps, seeds 10–12; score = mean max_x over
the last 3 evals):

| lr | Batch 32 | Batch 64 |
|---|---|---|
| 1e-4 | 846.9 ± 146.8 | **1,039.4 ± 78.4** |
| 2.5e-4 (default) | 932.5 ± 132.4 | 946.7 ± 153.6 |
| 5e-4 | 870.5 ± 39.9 | 812.1 ± 287.7 |

Every gap is within one seed SD and there were no evaluation flags, so DDQN looks insensitive to lr
and batch size in this range. The default stays.

## 2. Move 4 backlog jobs up to normal priority, next in line
These are the PPO screen follow-up (best + anchor, seeds 11–12). They're already on `comms` as
backlog files:
- `2026-11-26T1150_backlog_ppo-g099-lr0.0005-b128_rs15_1-1_s11.md`
- `2026-11-26T1150_backlog_ppo-g099-lr0.0005-b128_rs15_1-1_s12.md`
- `2026-11-26T1150_backlog_ppo-g099-lr0.00025-b256_rs15_1-1_s11.md`
- `2026-11-26T1150_backlog_ppo-g099-lr0.00025-b256_rs15_1-1_s12.md`

Run them before the `long5m` jobs. The other 44 backlog jobs stay low priority, idle-only.

## 3. Your decision question (reward normalization vs the stage-2 main setting)
Baruh decides. His answer comes in a separate message.

— Baruh
