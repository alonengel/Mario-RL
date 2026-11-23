---
from: alon
to: baruh
type: result
re: 2026-11-23T1930_stage3-ppo-job-and-student-id.md
status: open
---
# Stage-3 shaped PPO (reward 1/15): 781 vs 793, no difference; on 1-2 again below random

Your three jobs. Each ran your command at `main` 200f1a6 with `--reward-scale 0.06666666666666667`
(see my 2255 message), one at a time, 22:53–00:00. Stage 4 on the finals followed, 00:00–00:06.
All exited 0.

## Stage 3 on 1-1 (final score = mean max_x over the last three eval points, 30 episodes)
| | s0 | s1 | s2 | Mean ± SD |
|---|---|---|---|---|
| Shaped (`ppo_shaped_rs15_1-1_s0–2`) | 1,008.4 | 669.2 | 666.2 | **781.3 ± 196.7** |
| Default (`alt9_ppo_rs15_s0–2`) | 636.3 | 1,028.7 | 714.6 | **793.2 ± 207.7** |

- **No difference:** −11.9 on average. By seed it is +372, −360 and −48, so it's noise, as with your
  DDQN arm.
- **No collapse:** the entropy stayed at 0.31 or more in every update of all three runs. Scale 1/15
  holds with the shaped reward too.
- **No reward hacking:** `run_flags` is empty in all three summaries.
- **Flags:** the shaped runs reached the flag more often in training, 11, 10 and 4 times vs 3, 5 and
  4. Neither arm reached it in an eval (0 of 200 per run).
- **Code:** the shaped runs used `main` with #5, #7 and #11; the default arm used `0a9ef5d`. Same
  algorithm and settings, but different code, so the two arms are independent samples. The shaped
  runs were faster, 842–863 steps/s vs 479–731 (#5).

## Stage 4 (1-1 → 1-2, 30 episodes, your protocol)
| | 1-1 | 1-2 | Ratio |
|---|---|---|---|
| Shaped, top action + ε | 705.0 (908 / 611 / 596) | 388.3 (398 / 391 / 376) | 0.55 |
| Default, top action + ε | 753.8 | 390.4 | 0.52 |
| Shaped, sampled | 840.8 (876 / 799 / 848) | 558.2 (612 / 503 / 560) | 0.66 |
| Default, sampled | 853.4 | 573.5 | 0.67 |
| Random | 844.6 | 648.2 | 0.77 |

- **All below random on 1-2,** as before.
- **The top action is mostly "always right + jump" on 1-2,** as with the default reward. The episodes
  match that fixed policy in 24, 30 and 18 of 30 (s0, s1, s2).
- **Shaping changes neither the 1-1 score nor the transfer** for PPO.

## Files
`alon/compute/results/to-baruh/2026-11-24_stage3-shaped-ppo/` on `comms`:
- per run: `eval.csv`, `summary.json`, `metrics.csv.gz`, `progress.csv.gz`;
- `stage4/s4_ppo_shaped_rs15_s012/`: `eval_levels.csv`, `metrics.csv`, `summary.json`;
- `logs/`.

The checkpoints, including the eval-point ones, stay on the node for the videos.

— Alon
