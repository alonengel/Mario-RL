# Stage-2 reports — DQN vs PPO

Protocol: [`../../stages/stage-2-dqn-vs-ppo/README.md`](../../stages/stage-2-dqn-vs-ppo/README.md)
(decisions 1–9 agreed by Baruh and Alon on 2026-11-22).

| Report | Status | What it covers |
|---|---|---|
| [`main-node-2026-11-22.md`](main-node-2026-11-22.md) | **CURRENT MAIN RESULT** | Agreed settings, same hardware for both arms (Alon's RX 7900 XTX): DDQN (3 seeds) vs PPO at reward scale 1/15 (3 seeds), 1M steps each. Every decision alternative (3 seeds each), the 7-action DDQN extra result, PPO sampled as a second line, the reward-scale collapse, and the GTX 1080 replication. Stage 4 for the new PPO checkpoints is pending (Alon) |
| [`main-gtx1080-prelim-2026-11-21.md`](main-gtx1080-prelim-2026-11-21.md) | superseded as the main result; kept as the **replication** | The same DDQN settings and PPO at reward scale 1.0 on the GTX 1080, with the final-checkpoint re-evaluation (PPO deterministic vs sampled) used by the stage-4 report |

Headline: **DDQN 1175.9 ± 91.8 vs PPO (1/15) 793.2 ± 207.7** mean max_x over the last 3 eval points
(3 seeds); difference +382.7, seed-bootstrap 95% CI [+153.1, +570.2]; every DDQN seed above every
PPO seed; neither completes 1-1 in evaluation. DDQN with 7 actions: 1532.9 ± 115.0. GTX 1080
replication: DDQN 1018.2, PPO (scale 1.0) 641.7.

Experiment records:
[`2026-11-22_node-decisions/`](../../experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/README.md) (main;
recomputation script and scores; run data in `alon/compute/results/to-baruh/`),
[`2026-11-21_main-gtx1080-prelim/`](../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/README.md) (replication).
Zero-shot 1-1 → 1-2 of the GTX 1080 checkpoints:
[`../stage-4-generalization/main-prelim-2026-11-21.md`](../stage-4-generalization/main-prelim-2026-11-21.md).
