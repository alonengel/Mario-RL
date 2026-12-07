# Stages — the project roadmap

The project moves through numbered stages. Each stage has a goal, exit criteria that say when it is
done, and a folder under `public/stages/` with its run instructions. Results of every stage go to
[`../experiments/`](../experiments/README.md) (one folder per run) and
[`../reports/`](../reports/README.md) (one folder per stage, feeding the final report).

The plan behind the later stages is in
[project-background.md](../docs/agent-instructions/project-background.md).

```mermaid
flowchart LR
    S0["Stage 0<br/>Environment"] --> S1["Stage 1<br/>Baseline DDQN"]
    S1 --> S2["Stage 2<br/>DQN vs PPO"]
    S2 --> S3["Stage 3<br/>Reward shaping"]
    S3 --> S4["Stage 4<br/>Generalization 1-1 → 1-2"]
    S4 --> S5["Stage 5<br/>Report + talk"]
    S4 --> S6["Stage 6<br/>Novelty"]
    S6 --> S5
```

## Status

| # | Stage | Status | Folder |
|---|---|---|---|
| 0 | Environment | 🟡 in progress | [`stage-0-environment/`](stage-0-environment/README.md) |
| 1 | Baseline (tutorial DDQN on our stack) | ✅ done (merged in PR #3); pipeline works; learning not shown at stage 1; ROCm check done 2026-11-20 (same numbers as the GTX 1080) | [`stage-1-baseline/`](stage-1-baseline/RUN.md) |
| 2 | DQN vs PPO | ✅ decisions 1–9 agreed (2026-11-22); main runs done on Alon's node (3 seeds × 2 algorithms, 1M steps, PPO reward 1/15; [report](../reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md)); GTX 1080 replication ([report](../reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md)) | [`stage-2-dqn-vs-ppo/`](stage-2-dqn-vs-ppo/README.md) |
| 3 | Reward shaping | ✅ main comparison complete on both algorithms (decisions 1–4 decided by Baruh 2026-11-23): DDQN on the GTX 1080, shaped 832.8 ± 224.3 vs default 1,018.2 ± 115.2 ([report](../reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md)); PPO 1/15 on Alon's node, shaped 781.3 ± 196.7 vs default 793.2 ± 207.7 ([report](../reports/stage-3-reward-shaping/ppo-node-2026-11-24.md)); 3 + 3 seeds × 1M each; no detectable difference with 3 seeds, no hacking flagged, no PPO collapse. Decision 5 (tuning) in progress: DDQN grid on the GTX 1080, PPO screen on the node. Videos of the GTX checkpoints recorded ([VIDEOS.md](stage-3-reward-shaping/VIDEOS.md); node checkpoints not yet). Open: threshold re-tuning | [`stage-3-reward-shaping/`](stage-3-reward-shaping/README.md) |
| 4 | Generalization 1-1 → 1-2 | 🟢 main checkpoints evaluated: stage-2 agreed checkpoints on the node (DDQN, PPO 1/15 both modes, 7-action DDQN) and stage-3 shaped DDQN on the GTX 1080 ([report](../reports/stage-4-generalization/main-node-2026-11-22.md)); every agent below random play on 1-2; videos open | [`stage-4-generalization/`](stage-4-generalization/README.md) |
| 5 | Report + talk | 🟡 draft in `public/reports/final/` (sections, figures, talk); assembly to 20 pages in progress | [`stage-5-report/`](stage-5-report/README.md); plan: [`final-report-outline.md`](../reports/final-report-outline.md) |
| 6 | Novelty: train for transfer (DDQN) + why PPO collapses (PPO) | 🟢 21 runs + 8 eval jobs done (node, 2026-11-26), recomputed 2026-11-27: reward-normalised PPO 1,863 on 1-1 (best; below random on 1-2); DDQN "all three" 1-2 +137 (suggestive). Open: re-push of `runs/` files | [`stage-6-novelty/`](stage-6-novelty/README.md) |

Update this table through a PR whenever a stage changes status.

## Stage 0 — Environment (everyone can run)
- **Goal:** every member's machine runs the pinned stack (Python 3.13, torch 2.14, gymnasium ≥ 1.0,
  gym-super-mario-bros 9.1.0, nes-py 9.0.1) and the team smoke test.
- **Exit criteria:** every member has a venv outside the repo, `public/project/scripts/smoke_test.py`
  runs with a finite loss on their machine, and the output is reported through comms. The member
  table in the stage-0 README is all ✅.
- **Folder:** [`stage-0-environment/`](stage-0-environment/README.md), with
  [AI-SETUP-PROMPT.md](stage-0-environment/AI-SETUP-PROMPT.md) and
  [ASSETS.md](stage-0-environment/ASSETS.md) (everything that is not in git).

## Stage 1 — Baseline (tutorial DDQN reproduced on our stack)
- **Goal:** reproduce the PyTorch Mario tutorial's Double DQN on gym-super-mario-bros 9.x (Gymnasium
  5-tuple API, new reward) and get a first learning curve on 1-1. Random and Always-Right baselines
  give the floor.
- **Exit criteria:** the code is in `public/project/src/baseline_ddqn/`; a smoke run finishes and
  writes `metrics.csv` + `summary.json` following the listener script rules; at least one pilot
  (≤ 100k steps) is logged in `experiments/stage-1-baseline/`; a report is in
  `reports/stage-1-baseline/`.
- **Exit criteria status (2026-11-19, branch `baruh/stages-0-1`, not merged yet):**

  | Criterion | Status | Evidence |
  |---|---|---|
  | Code in `public/project/src/baseline_ddqn/` | ✅ | DDQN port + non-learning baselines (`baselines.py`, `evaluate_baselines.py`) |
  | Smoke run writes `metrics.csv` + `summary.json` (listener rules, STOP file) | ✅ | [`2026-11-19_smoke-run`](../experiments/stage-1-baseline/2026-11-19_smoke-run/README.md) |
  | Pilot (≤ 100k steps) logged | ✅ | [`2026-11-19_ddqn-pilot-100k`](../experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/README.md) (1 seed); floor: [`2026-11-19_baselines-1-1`](../experiments/stage-1-baseline/2026-11-19_baselines-1-1/README.md) |
  | Report in `reports/stage-1-baseline/` | ✅ | [`baselines-and-pilot.md`](../reports/stage-1-baseline/baselines-and-pilot.md) |
  | ROCm check (RX 7900 XTX) | ✅ Alon, 2026-11-20 | same numbers as the GTX 1080 (not an exit criterion) |

  Main finding: the pipeline works; learning is not shown at stage 1 (the 100k pilot beats
  Always-Right clearly and Random only weakly). The epsilon schedule for 0.5–1M-step runs is an open decision for stage 2.
- **Folder:** [`stage-1-baseline/`](stage-1-baseline/RUN.md). Reports:
  [`../reports/stage-1-baseline/`](../reports/stage-1-baseline/).

## Stage 2 — DQN vs PPO
- **Goal:** a fair comparison of Double DQN and PPO under the same step budget on 1-1.
- **Exit criteria:** ≥ 3 seeds per algorithm at 0.5–1M steps, learning curves and the metrics from
  project-background.md (completion rate, max x-progress, mean return, sample efficiency, variance
  across seeds) in `reports/stage-2-dqn-vs-ppo/`.

## Stage 3 — Reward shaping
- **Goal:** env default reward vs our shaped reward (progress, completion, death/stall penalties),
  watching for reward hacking. Limited tuning (learning rate, batch size) of the better algorithm.
- **Exit criteria:** ≥ 3 seeds per reward variant, comparison table and plots, qualitative notes from
  videos in `reports/stage-3-reward-shaping/`.
- **Folder:** [`stage-3-reward-shaping/`](stage-3-reward-shaping/README.md) (100k PPO pilot; main
  comparison with DDQN on the GTX 1080, [report](../reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md),
  and with PPO on the node, [report](../reports/stage-3-reward-shaping/ppo-node-2026-11-24.md)). Pilot:
  [`../reports/stage-3-reward-shaping/pilot-2026-11-20.md`](../reports/stage-3-reward-shaping/pilot-2026-11-20.md). Code: `public/project/src/shaping/` (`python -m shaping.selfcheck`).

## Stage 4 — Generalization 1-1 → 1-2
- **Goal:** zero-shot evaluation on 1-2 of the agents trained on 1-1. Never tune on 1-2.
- **Exit criteria:** evaluation results for every main configuration and success/failure videos (kept
  off git, see ASSETS.md) in `reports/stage-4-generalization/`.
- **Folder:** [`stage-4-generalization/`](stage-4-generalization/README.md) (protocol; main result:
  [`main-node-2026-11-22.md`](../reports/stage-4-generalization/main-node-2026-11-22.md)). Code: `public/project/src/generalization/` (`python -m generalization.selfcheck`),
  node wrapper `public/project/scripts/eval_generalization.py`. Evaluator check:
  [`../reports/stage-4-generalization/evaluator-check-2026-11-20.md`](../reports/stage-4-generalization/evaluator-check-2026-11-20.md).

## Stage 5 — Report + talk
- **Goal:** the 8–20 page report, a reproducible README, and the 15-minute talk.
- **Exit criteria:** a reproducibility check from a clean clone, then the final files in
  `public/submissions/` (🔒 Baruh or Michel approval only, asked before every write).
- **Folder:** [`stage-5-report/`](stage-5-report/README.md) (deliverables + reproducibility
  checklist). Plan: [`../reports/final-report-outline.md`](../reports/final-report-outline.md).
