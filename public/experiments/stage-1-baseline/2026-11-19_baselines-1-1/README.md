# 2026-11-19_baselines-1-1

| Field | Value |
|---|---|
| Stage | `stage-1-baseline` |
| Author | Baruh (agent) |
| Date | 2026-11-19 |
| Git commit | `a1aa6c40b90d421815cf570a0c3b1d653a4468c7` (HEAD of `baruh/stages-0-1`). The evaluator (`baselines.py`, `evaluate_baselines.py`, `scripts/eval_baselines.py`) was **not committed yet** at run time; it ships in the same PR as this record |
| Machine | Baruh's PC, NVIDIA GTX 1080 (not used: the policies need no network, everything runs on the CPU), torch 2.14.0+cu126, Python 3.13.13, Windows 10 |
| Config | `config.yaml` (in this folder; the `config` block of each `summary.json`) |
| Seeds | 0, 1, 2 for `random`; 0 only for `always_right` / `always_right_jump` (deterministic, see Notes) |
| Episodes | 30 per policy and seed, cap of 2,000 agent steps per episode |
| Wall time | s0: 69.4 s (7,656 steps, all three policies); s1: 63.3 s (7,183 steps); s2: 38.4 s (4,360 steps). About 110 to 114 agent steps/s |
| Heavy outputs | none (no checkpoints). Run folders: Baruh's PC, `A:\courses\reinforcement learning\project\runs\stage-1-baseline\baselines_1-1_s{0,1,2}\` |

## Command
From the repo root (rebuilt from `config.run` in each `summary.json`):
```
python public/project/scripts/eval_baselines.py --out <runs>\stage-1-baseline\baselines_1-1_s0 --policy all    --episodes 30 --seed 0 --max-steps-per-episode 2000 --print-every 0
python public/project/scripts/eval_baselines.py --out <runs>\stage-1-baseline\baselines_1-1_s1 --policy random --episodes 30 --seed 1 --max-steps-per-episode 2000 --print-every 0
python public/project/scripts/eval_baselines.py --out <runs>\stage-1-baseline\baselines_1-1_s2 --policy random --episodes 30 --seed 2 --max-steps-per-episode 2000 --print-every 0
```
The env is `make_env()` with the DDQN's settings (actions `[[right], [right, A]]`, skip 4,
grayscale, 84x84 torch resize, stack 4, 9.1.0 default reward), so the numbers are the floor for
the stage-1 DDQN.

## Question
What do non-learning policies score on 1-1 with the DDQN's exact env and action set? This is the
floor any learned agent has to beat.

## Results
| Run | Completion rate | Max x-progress: mean ± std / median / max | Mean return ± std | Median return [min, max] | Mean length | Distinct episodes |
|---|---|---|---|---|---|---|
| random s0 | 0.00 | 633.2 ± 326.8 / 692.5 / 1414 | 545.6 ± 301.0 | 611 [223, 1302] | 175.2 | 22/30 |
| random s1 | 0.00 | 793.9 ± 347.6 / 722.5 / 1418 | 695.4 ± 318.8 | 639.5 [223, 1296] | 239.4 | 29/30 |
| random s2 | 0.00 | 558.2 ± 308.5 / 296 / 1140 | 477.3 ± 283.3 | 238 [224, 1036] | 145.3 | 18/30 |
| **random, 3 seeds pooled (n = 90)** | **0.00** | **661.7 ± 342.5 / 695 / 1418** | **572.8 ± 314.8** | | | |
| always_right s0 | 0.00 | 296 (every episode) | 231.0 ± 0 | 231 | 40.0 | 1/30 |
| always_right_jump s0 | 0.00 | 296 (every episode) | 231.0 ± 0 | 231 | 40.0 | 1/30 |

- Std is the population std over episodes. Across seeds, the random policy's mean max_x is
  661.7 ± 120.4 (sample std, n−1, of the 3 seed means) and its mean return 572.8 ± 111.5.
- Share of random episodes past the first Goomba (max_x > 296): 62%. Past x = 1000: 17%.
- All 180 episodes ended with `terminated` (Mario's first death; see Notes). None reached the
  flag or the 2,000-step cap.

Files: `s0/`, `s1/`, `s2/` hold each run's `metrics.csv` (one row per episode:
`episode, policy, seed, return, length, max_x, flag_get, end_reason, wall_time`) and
`summary.json` (per-policy statistics, config, versions, git), copied unchanged.

## Notes
- **Throughput is not clean:** these runs overlapped with the first minutes of the DDQN pilot on
  the same PC (14:15–14:18 vs 14:14–14:35 UTC).
- **The fixed policies are one sample, not 30.** The emulator is deterministic, so
  `always_right` and `always_right_jump` replay the same episode every time (std 0, 1 distinct
  episode). They were run for seed 0 only.
- **`always_right_jump` is not continuous jumping.** Holding A gives one jump at the start;
  after landing Mario walks, and the trace then matches `always_right` step for step. Both die at
  the first Goomba (x = 296, agent step 40). A useful "jump" reference has to press and release
  A (e.g. alternate the two actions, or jump every k steps), which this action set cannot express
  without a NOOP/right-only frame. Not added here.
- **One life per episode.** `SuperMarioBros-1-1-v0` is a single-stage env, and in
  gym-super-mario-bros 9.1.0 `_get_terminated()` returns `_is_dying or _is_dead or _flag_get`
  for single-stage envs. So an episode ends at the first death, not after 3 lives. Same for the
  DDQN.
- **Seed-to-seed spread is large** (s2 median max_x 296 against about 700 for s0 and s1). Compare
  learned agents against the pooled 90 episodes, and use at least 3 seeds.
