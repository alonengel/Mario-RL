# Stage-2 reports — DQN vs PPO

Protocol: [`../../stages/stage-2-dqn-vs-ppo/README.md`](../../stages/stage-2-dqn-vs-ppo/README.md)
(draft; decisions 1–9 not yet approved by the team).

| Report | Status | What it covers |
|---|---|---|
| [`main-gtx1080-prelim-2026-11-21.md`](main-gtx1080-prelim-2026-11-21.md) | **PRELIMINARY** | PPO 3/3 seeds + DDQN 1/3 seeds at 1M steps on the GTX 1080, proposed settings. Per-run and per-algorithm numbers, PPO deterministic vs sampled (decision 8), throughput. **No DDQN-vs-PPO conclusion** (DDQN n = 1) |

Experiment record: [`../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/`](../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/README.md).
Zero-shot 1-2 numbers for the same checkpoints:
[`../stage-4-generalization/main-prelim-2026-11-21.md`](../stage-4-generalization/main-prelim-2026-11-21.md).

The final stage-2 report (exit criterion 5 of the protocol) needs: the team's decisions, all
3 DDQN seeds, and learning curves with the seed mean and min–max band for both algorithms.
