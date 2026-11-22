# Stage-2 reports — DQN vs PPO

Protocol: [`../../stages/stage-2-dqn-vs-ppo/README.md`](../../stages/stage-2-dqn-vs-ppo/README.md)
(draft; decisions 1–9 not yet approved by the team).

| Report | Status | What it covers |
|---|---|---|
| [`main-gtx1080-prelim-2026-11-21.md`](main-gtx1080-prelim-2026-11-21.md) | **PRELIMINARY** | All 6 main runs finished (PPO 3/3, DDQN 3/3 seeds, 1M steps) on the GTX 1080 with the *proposed* settings. Per-run and per-algorithm (mean ± std, seed-bootstrap CI) final numbers on 1-1, learning curves, sample efficiency, throughput, PPO deterministic vs sampled (decision 8), random floor re-measured with the stage-2 evaluator |

Headline (preliminary): on 1-1 DDQN is ahead of PPO for all 3 seeds. The size of the gap depends on
decision 8 (PPO eval mode). Neither algorithm solves 1-1, and on 1-2 (zero-shot) the order changes:
[`../stage-4-generalization/main-prelim-2026-11-21.md`](../stage-4-generalization/main-prelim-2026-11-21.md).

Experiment record: [`../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/`](../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/README.md).
Final-checkpoint re-evaluation (1-1 and 1-2, both PPO modes):
[`../../experiments/stage-4-generalization/2026-11-21_main-prelim/`](../../experiments/stage-4-generalization/2026-11-21_main-prelim/README.md).

The final stage-2 report (exit criterion 5 of the protocol) still needs the team's decisions 1–9.
After that, either these runs are accepted as the main runs, or the runs are repeated with the approved settings (node).
