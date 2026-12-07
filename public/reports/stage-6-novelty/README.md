# reports/stage-6-novelty/ — train for transfer (DDQN) and why PPO collapses (PPO)

Findings of [stage 6](../../stages/stage-6-novelty/README.md).
- **Status (2026-11-27):** all 21 training runs and 8 stage-4 jobs done on Alon's node (2026-11-26),
  recomputed by Baruh's agent.
- **Decision (Baruh, 2026-11-27):** the stage-2 main comparison stays as pre-registered. Reward-normalised
  PPO is the headline result of novelty B.

## Files
| File | What it is |
|---|---|
| [`main-node-2026-11-27.md`](main-node-2026-11-27.md) | **Main result.** Novelty A: DDQN + aug shift / random starts / sticky 0.25 / all three. Novelty B: PPO scale 1.0 + reward normalisation, ± advantage normalisation at 1.0 and 1/15. 3 seeds each, 1M steps, 1-1 and zero-shot 1-2, contrasts with bootstrap CIs, cross-check against Alon's message |

## Main result in one table
Score = mean max_x over the last 3 eval points (30 episodes) on 1-1. Stage 4 = final checkpoint, 30
episodes per level (PPO: top action + ε). Mean ± sample std over 3 seeds. Random play: 844.6 (1-1),
648.2 (1-2).

| Group | 1-1 score | Stage-4 1-1 | Stage-4 1-2 | 1-2 − random |
|---|---|---|---|---|
| DDQN baseline (stage 2) | 1,175.9 ± 91.8 | 1,122.1 | 447.5 | −200.7 |
| DDQN + aug shift | 768.2 ± 47.6 | 868.3 | 364.3 | −283.9 |
| DDQN + random starts | 862.1 ± 228.5 | 835.1 | 475.1 | −173.1 |
| DDQN + sticky 0.25 | 774.0 ± 51.8 | 837.4 | 428.8 | −219.4 |
| DDQN + all three | 774.0 ± 58.1 | 805.1 | **584.0** | −64.2 (CI covers 0) |
| PPO 1.0 (stage 2) | 637.5 ± 145.2 | 628.3 | 255.5 | −392.7 |
| PPO 1/15 main (stage 2) | 793.2 ± 207.7 | 753.8 | 390.4 | −257.8 |
| **PPO 1.0 + reward normalisation** | **1,863.2 ± 293.3** | **1,739.6** | 367.6 | −280.6 |
| PPO 1.0, no advantage normalisation | 689.2 ± 161.9 | 815.0 | 273.1 | −375.1 |
| PPO 1/15, no advantage normalisation | 930.8 ± 82.3 | 874.5 | 410.3 | −237.9 |

- **Reward normalisation vs PPO 1/15 main:** +1,070.0 (unpaired CI [+739.6, +1,378.1]).
- **Reward normalisation vs stage-2 DDQN:** +687.3 ([+395.1, +934.5]).
- **Transfer:** below random on 1-2.
- **DDQN all three vs baseline on 1-2:** +136.6 (paired [+40.4, +224.3], unpaired [−35.4, +307.9]):
  suggestive only.
