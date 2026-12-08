# DDQN vs PPO at 5M steps

| Field | Value |
|---|---|
| Stage / author / date | stage 2; runs: Alon, 2026-11-27/28; record: Baruh's agent, 2026-12-08 |
| Commit | `bf259b1` |
| Machine | Alon's node: RX 7900 XTX, torch 2.14.0+rocm10.1.0, Python 3.14.3 |
| Runs | `long5m_ddqn_s0-2` (gamma 0.9), `long5m_ppo_rs15_s0-2` (gamma 0.99, reward 1/15): the stage-2 main settings, 5M steps instead of 1M |
| Source (`comms`) | `alon/compute/results/to-baruh/2026-11-27_unattended-part1/` (DDQN), `.../2026-11-28_unattended-part2/` (PPO); messages `alon/comms/to-baruh/2026-11-27T1410`, `2026-11-28T0155` |

## Result
Score = mean max x over the last 3 eval points (30 episodes); flags = how many of those episodes reached the flag. The columns before 5M use the last 3 eval points up to that step of the **same 5M runs**.

| Mean of 3 seeds | 1M | 2M | 3M | 4M | **5M** | 5M per seed | Flags at 5M |
|---|---|---|---|---|---|---|---|
| DDQN | 848.7 | 1,392.0 | 1,470.5 | 1,361.4 | **1,707.6 ± 103.0** | 1,591.2 / 1,744.8 / 1,786.8 | 8 / 90 |
| PPO | 809.8 | 1,758.6 | 1,809.9 | 1,996.6 | **1,904.7 ± 246.1** | 2,034.2 / 2,059.0 / 1,620.9 | 27 / 90 |

- PPO's mean is ahead from 2M on and it reaches the flag more often. At 5M the gap (+197) is smaller than PPO's
  seed spread, so 3 seeds do not settle the order.
- **Not the stage-2 runs:** at 1M the two are level here; in stage 2 they were 1,176 (DDQN) and 793 (PPO).
  The DDQN seeds' first 1M scores equal `fast1m_ddqn` in [2026-11-23_node-determinism](../2026-11-23_node-determinism/README.md),
  another sample of the same settings.

## Limits
- PPO's learning rate falls to 0 over the whole run, so a 5M run at 1M is not the same as a 1M run. Exploration decay for DDQN
  takes 100k steps in both.
- The two use different discounts (0.9 and 0.99). See [2026-11-28_node-tuning](../../stage-3-reward-shaping/2026-11-28_node-tuning/README.md).
- 10 episodes per eval point: single points are noisy.

## Files
- `runs.csv`: one row per run (score, flags, commit, time, source folder). `eval_curve.csv`: the evaluation curve of every run. `config.json`: shared config + each run's differences.
Written by [`collect_node_records.py`](../../../project/scripts/collect_node_records.py), which recomputes every score from
the run's `eval.csv` and checks it against the run's `summary.json`:
```
python public/project/scripts/collect_node_records.py --comms <checkout of the comms branch>
```
Per-episode data, training logs and full summaries stay in the source folder on `comms`.
