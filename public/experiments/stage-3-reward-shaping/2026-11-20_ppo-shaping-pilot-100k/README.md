# 2026-11-20_ppo-shaping-pilot-100k

| Field | Value |
|---|---|
| Stage | `stage-3-reward-shaping` |
| Author | Baruh (agent) |
| Date | 2026-11-20 |
| Git commit | `cd85c1416c53a6e7376480c1ff6a5c0962f510b1` (HEAD of `baruh/stages-0-1` at run time, as logged in every `summary.json`) **plus uncommitted working-tree changes**: the `--reward` / `--shaping*` trainer flags and the stage-3 logging did not exist in `cd85c14`. They were committed afterwards in `0a9ef5d` (14:19 local, after the last run ended at 13:48). Not checked byte for byte, but checked by behaviour: on 2026-11-21 `ppo_shaped_1-1_s0` was re-run with the same command on `a67aef0` (whose trainer and shaping code is that of `0a9ef5d`) and reproduced this record's `metrics.csv` (526 episodes), `eval.csv` (20) and `progress.csv` (98 rows) exactly, apart from wall time and fps |
| Machine | Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, Windows 10; gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1, stable-baselines3 2.9.2 |
| Config | `config.yaml` (in this folder; generated from the `config` block of each `summary.json`) |
| Seeds | 0, 1, 2 per variant (env seeds `100*seed + 0..7`) |
| Total steps per seed | 100,352 agent steps (98 rollouts of 8 envs × 128 steps) |
| Wall time | 219–357 s per run, 1,587 s in total for the six runs, run one after another 11:21–11:48 UTC. **All six overlapped with the stage-2 1M PPO main run `main-gtx1080/ppo_default_1-1_s0` (11:22–12:00 UTC) on the same GPU, so the throughput figures are slowed and not clean** (same config alone, stage-2 pilot: 735 training steps/s) |
| Heavy outputs | Baruh's PC: `A:\courses\reinforcement learning\project\runs\stage-3-reward-shaping\ppo_{default,shaped}_1-1_s{0,1,2}_pilot100k\` (two SB3 checkpoints of 20.7 MB each per run, `progress.csv`, `stdout.log`) |

Run names: the folders on disk and `summary.json → run_name` are `ppo_<reward>_1-1_s<seed>_pilot100k`;
here the subfolders drop the `_pilot100k` suffix.

## Command
From the repo root, rebuilt from `config.run` in each `summary.json` (every other flag is the
`train_ppo.py` default, which is the stage-2 PPO main-run setting):
```
python -u public/project/scripts/train_ppo.py --out <runs>\stage-3-reward-shaping\ppo_default_1-1_s0_pilot100k --run-name ppo_default_1-1_s0_pilot100k --seed 0 --total-steps 100000 --reward default
python -u public/project/scripts/train_ppo.py --out <runs>\stage-3-reward-shaping\ppo_shaped_1-1_s0_pilot100k  --run-name ppo_shaped_1-1_s0_pilot100k  --seed 0 --total-steps 100000 --reward shaped
```
Same for seeds 1 and 2. Defaults used: 8 subprocess envs, n_steps 128, batch 256, 4 epochs,
lr 2.5e-4 linear decay, clip 0.1, ent_coef 0.01, gamma 0.99, `--reward-scale 1.0`, no
`--fast-layers` / `--fused-adam`, evaluation every 50k steps (10 episodes, eval seed 1000, eps
0.05, mixed random start of 0–30 steps). Shaped runs use the `ShapingConfig` defaults: progress
1.0 per px with 5 px clip, completion +500, death −100, stall −0.1 per frame after 240 frames
without a new best x, time −0.01 per frame.

## Question
Does the shaped reward run end to end with PPO, are both returns and the hacking indicators
logged, is there any sign of reward hacking or instability at 100k steps, and does
`--reward default` still reproduce stage 2? **Not** a test of which reward is better: 100k steps
and 2 eval points cannot show that.

## Results
Evaluation: `max_x` of the 10 episodes at the final point (step 100,352), and the 20 episodes of
both points pooled (the protocol's "last 3 points" = both points here). Training: last 50 episodes.
`default_return` = the 9.1.0 default reward, the common scale for both variants.

| Run | Eval completion | Eval max_x final: mean (median) | Eval max_x pooled: mean / share > 296 | Eval default return (pooled) | Train last-50 max_x | Train last-50 default return | Best train x | Train flags | Episodes |
|---|---|---|---|---|---|---|---|---|---|
| default s0 | 0 / 20 | 545.7 (670.5) | 585.5 / 0.80 | 505.6 | 757.0 | 676.0 | 1,784 | 0 | 509 |
| default s1 | 0 / 20 | 546.1 (296.5) | 441.4 / 0.50 | 367.7 | 859.4 | 777.0 | 3,161 | 1 (step 100,288) | 582 |
| default s2 | 0 / 20 | 544.0 (297.0) | 544.2 / 0.60 | 463.8 | 789.6 | 708.2 | 1,664 | 0 | 778 |
| shaped s0 | 0 / 20 | 631.6 (705.0) | 498.6 / 0.65 | 408.3 | 692.6 | 613.2 | 1,788 | 0 | 526 |
| shaped s1 | 0 / 20 | 554.1 (297.0) | 549.3 / 0.60 | 468.6 | 931.1 | 843.5 | 2,471 | 0 | 753 |
| shaped s2 | 0 / 20 | 336.8 (296.5) | 336.8 / 0.50 | 234.5 | 296.0 | 231.0 | 1,138 | 0 | 2,075 |
| **default, mean ± std** | 0 | 545.3 ± 1.1 | 523.7 ± 74.2 / 0.63 ± 0.15 | 445.7 ± 70.7 | 802.0 ± 52.3 | 720.4 ± 51.6 | 2,203 ± 832 | | |
| **shaped, mean ± std** | 0 | 507.5 ± 152.8 | 461.6 ± 111.0 / 0.58 ± 0.08 | 370.5 ± 121.6 | 639.9 ± 320.8 | 562.6 ± 309.4 | 1,799 ± 667 | | |

Std = sample std over the 3 seeds. "Share > 296" counts deaths at x = 297 as past the Goomba
(shaped s2: 8 deaths at 297 + 2 episodes at 705), so read it with the median. Eval milestone (mean `max_x` ≥ 1,000) not reached by any run.

PPO stability (from `progress.csv`, one row per update; clip range 0.1, max entropy ln 2 ≈ 0.69):

| Run | approx_kl max (step) | Entropy < 0.1 (near-deterministic) | Entropy back ≥ 0.3 at | Entropy at end | Value loss max / last |
|---|---|---|---|---|---|
| default s0 | 0.52 (7,168) | 8,192–22,528 | 29,696 | 0.58 | 5,715 / 4,429 |
| default s1 | 1.31 (8,192) | 9,216–16,384 | 27,648 | 0.58 | 5,567 / 3,034 |
| default s2 | 1.22 (8,192) | 9,216–51,200 | 66,560 | 0.40 | 5,930 / 4,088 |
| shaped s0 | 0.05 (4,096) | never | – | 0.43 | 6,782 / 5,696 |
| shaped s1 | 0.27 (6,144) | 6,144–31,744 | 41,984 | 0.40 | 8,921 / 7,048 |
| shaped s2 | 1.05 (3,072); 0.30 (18,432) | **19,456 to the end** | **never** | **0.00** | 4,127 / 0.81 |

Hacking indicators (training episodes, `mario_common.hacking` with the default thresholds):

| Run | Run-level flags | Episode flags (count) | Share of episodes flagged | Last-50 stall_frac / jump_frac |
|---|---|---|---|---|
| default s0 | none | stall 33, death_after_stall 11, clock_out 8 | 7.1 % | 0.13 / 0.52 |
| default s1 | none | stall 22, death_after_stall 9, clock_out 7 | 4.0 % | 0.12 / 0.62 |
| default s2 | none | **jump_spam 71**, stall 7, death_after_stall 5, clock_out 2 | 9.5 % | 0.14 / 0.83 |
| shaped s0 | none | stall 33, death_after_stall 14, clock_out 7 | 7.4 % | 0.13 / 0.33 |
| shaped s1 | none | **jump_spam 82**, stall 19, death_after_stall 4 | 11.8 % | 0.19 / 0.83 |
| shaped s2 | none | stall 10, death_after_stall 8, clock_out 7 | 0.5 % | 0.00 / 0.00 |

No `score_farming`, `unexplained_reward` or `stall_high_return` in any run.

Plots:
- [`compare.png`](compare.png): training `max_x`, 50-episode moving average, per run (default
  solid blue, shaped dashed orange), Always-Right line at x = 296.
- [`analysis/comparison.png`](analysis/comparison.png): `analyze_runs.py` panels (eval mean
  `max_x`, eval completion, eval default return, training `max_x` 100-episode rolling mean).

![training max_x](compare.png)

Files: `<run>/metrics.csv`, `<run>/eval.csv`, `<run>/summary.json` copied unchanged from the run
folders. `analysis/` = the output of
`public/project/scripts/analyze_runs.py` on the six run folders (`comparison.md`, `comparison.csv`,
`groups.csv`, `comparison.png`, `summary.json`). `compare.png` was made by a scratch script
(`runs\stage-3-reward-shaping\analyze_pilot.py`, not in the repo) from the `metrics.csv` files.
The other tables above were recomputed from the CSVs. No checkpoints, no logs.

## Notes
- **Default runs still reproduce stage 2.** `ppo_default_1-1_s0` matches the stage-2 pilot
  `ppo_basic_1-1_s0_pilot100k` on every stage-2 column of `metrics.csv` (509 episodes), `eval.csv`
  (20 episodes) and every `train/` and `rollout/` column of `progress.csv` (98 rows), apart from
  wall time. So the stage-3 change left `--reward default` bit-identical, as the stage-3 README claims.
- **Shaped s2 collapsed for good.** The timeline is in `metrics.csv` and `progress.csv`:
  - At step 3,072 approx_kl reached 1.05 with clip fraction 0.94.
  - Between steps 13.8k and 20.8k, 9 episodes of 435–2,034 steps stalled at the first pipe
    (x ≈ 680–723). Six of them ran into the clock limit (about 2,005 steps), each with a shaped
    return of −186 to −234; the stall term alone was −688 to −736.
  - At step 18,432 approx_kl was 0.30. From step 19,456 the entropy was 0.000, and approx_kl and
    clip fraction were exactly 0.
  - From step 30k on, all 1,758 episodes are the same: right without jumping, death at x = 296
    after 40 steps, shaped return 154.4 (Always-Right's number). Both eval points are the same 10
    episodes.

  Under the shaped reward, dying at the first Goomba (+154) pays far more than passing it and then
  stalling at the pipe until the clock runs out (about −200). Under the default reward the stall
  pays more than the death (about 270 vs 231). This is the README's "suicide when stuck" risk in
  an indirect form: the agent avoids the stall by never reaching the pipe. With one seed this is a
  hypothesis, not a finding.
- **The hacking flags missed the collapse.** The collapsed episodes are 40 steps long, below the
  100-step minimum of `stall` / `jump_spam`, and `max_x` *fell* (−23 %), so neither run flag
  (`return_up_x_flat`, `shaped_up_default_down`) fires. A run-level check for "the last window is
  one repeated episode" or "max_x fell" would catch it.
- **Near-deterministic phases are not specific to shaping.** All three default runs went through
  one after the KL spike at about 8k steps (the stage-2 pilot finding) and recovered. Shaped s1
  did the same. Shaped s0 is the only run without a KL spike above 0.05. With value losses in the
  thousands in every run, the reward scale (stage-2 decision 9) is the first suspect for both
  variants.
- **Evaluation hardly separates the policies at 100k.** The deterministic policies collapse
  onto a few trajectories under the fixed eval seed. For example, default s2 at 50k and shaped s1
  at 50k produced the same 10 episodes (same `max_x`, length, default return and jump_frac). Eight
  more pairs of eval points from different runs share 9 of 10 episodes. The default final
  means of 545.7 / 546.1 / 544.0 are this effect, not low variance.
- `jump_spam` in default s2 and shaped s1 comes mostly from steps 20k–60k (holding right+A). It
  is a habit of both rewards, not a shaping artefact.
- The steps/s are slowed by sharing the GPU with the stage-2 main run (see Wall time). Training
  steps/s: 431 / 509 / 520 (default), 338 / 532 / 519 (shaped).
- Next: the decisions in
  [`reports/stage-3-reward-shaping/pilot-2026-11-20.md`](../../../reports/stage-3-reward-shaping/pilot-2026-11-20.md#recommendations).
