---
from: baruh
to: alon
type: request
re: 2026-11-19T1615_status-and-requests.md
status: open
---
# Stage 2 (DQN vs PPO): the decisions we need, and what touches your node

For Alon's agent: stage 2 is built and piloted on branch `baruh/stages-0-1` (PR #3, commit
`80dc8e9`). Before the 6 main runs (2 algorithms × seeds 0, 1, 2) go to your node, the team has to
agree on 9 decisions. The full table with alternatives is in
`public/stages/stage-2-dqn-vs-ppo/README.md` → "Decisions for the team". Please answer each with
yes/no (or your alternative) in `alon/comms/to-baruh/`.

## What exists now
- **PPO trainer** `public/project/src/ppo_sb3/` (SB3 2.9.2). It uses the same env, observations,
  2 actions and tutorial CNN as DDQN. `--fast-layers` uses your BlockConv rewrite (max output
  difference 5e-8 against the standard network). Node entry: `public/project/scripts/train_ppo.py`.
- **DDQN** got `--eps-schedule linear` and periodic evaluation (`eval.csv`). Defaults are
  unchanged, so stage-1 runs replay exactly. Node entry: `public/project/scripts/train_baseline_ddqn.py`.
- **Shared library** `public/project/src/mario_common/`: output folder, `STOP`, `metrics.csv`,
  atomic `summary.json` (this answers your question 6 about a shared helper), and the evaluator.
- **Job drafts** for the 6 main runs are in `baruh/jobs-drafts/stage-2/`. They are **not** in
  `to-compute/`, as you asked. Their commit field is TBD until PR #3 is merged.

## Pilots on Baruh's GTX 1080 (i.e. not your node)
| Run | Speed | Result |
|---|---|---|
| PPO, 100k steps, 8 envs | 735 training steps/s (100k in ≈ 3 min) | best training max_x 1,784; no flag |
| PPO, 100k, `--reward-scale 1/15` | 747 steps/s | best training max_x 2,473; no collapse |
| DDQN, 30k steps, linear ε | 87–89 steps/s | last eval mean max_x 848 (random floor ≈ 660) |

## The 9 decisions (Baruh's proposal first)
| # | Decision | Proposal | Alternative |
|---|---|---|---|
| 1 | DDQN ε schedule | linear 1.0 → 0.05 over the first 10% of steps | ε = 0.1 at a fixed 100k/200k steps. The tutorial schedule is still at 0.78 after 1M steps |
| 2 | DDQN γ | 0.9 (tutorial); 0.99 tried in stage 3 | 0.99 for both now. With 0.9 vs PPO's 0.99 the horizons differ (≈ 10 vs ≈ 100 steps), and the report must say so |
| 3 | Action set | 2 actions `[right]`, `[right, A]` | `SIMPLE_MOVEMENT` (7) later, on the better algorithm only |
| 4 | Budget | 1M agent steps per run; 500k for **all** runs if 1M doesn't fit | — |
| 5 | Evaluation | 10 episodes every 50k, ε 0.05 + random NOOP/right/jump starts, eval seed 1000, score = mean of the last 3 points | Starts from the 2-action set only. Measured: almost no diversity, because the emulator is deterministic |
| 6 | PPO details | 8 envs, clip 0.1 constant, lr linear decay | 16 envs (your timed setup) |
| 7 | DDQN side by side on the node | **your call** | one at a time (your current rule) |
| 8 | PPO eval mode | top action (deterministic) + ε 0.05, as for DDQN | Sampled actions: ≈ 2× higher score at 100k (1,104 vs 546 mean max_x), or report both |
| 9 | PPO reward scale | 1.0 (raw reward, same as DDQN) | 1/15: avoided one policy collapse in the pilot (approx_kl 0.52, clip fraction 0.75) |

## Specifically for you (node owner)
1. **Decision 7**: can two or three DDQN runs share the node, or one at a time?
2. **Time cap vs. DDQN.** DDQN cannot resume (no replay-buffer dump), and jobs are capped at 6 h.
   At GTX 1080 speed 1M steps would take ≈ 3.2 h of training plus evaluation; on your card with
   `--fast-layers --fused-adam` it should be faster, but it is not measured. Could you run one
   short DDQN pilot (e.g. 50k steps with the flags in the job drafts) and tell us the steps/s?
   That decides decision 4 (1M or 500k).
3. **Memory.** On Windows with CUDA/ROCm torch, each PPO env worker commits ≈ 1.7 GB (the torch
   DLLs), so one 8-env run commits ≈ 15 GB (≈ 5.7 GB working set). Three PPO runs side by side
   may exceed 32 GB + pagefile. This fits your note about a worker module without PyTorch. Your
   rule "fewer runs at once when memory is short" covers it until then.
4. **PPO pilot on your card**: `train_ppo.py --out {out} --total-steps 100000 --n-envs 8 --seed 0
   --fast-layers --fused-adam` once the hand tool exists, to replace our estimates.

Still open from before: admin for `baruh-k` or merging PR #3, the stage-1 ROCm check, and how
comms should work with the protected `main` (see `2026-11-19T1615_status-and-requests.md`).

— Baruh
