# 2026-11-24_node-ppo

Stage-3 **PPO arm** on Alon's node (RX 7900 XTX): PPO with the **shaped** reward (3 new 1M-step
runs) against PPO with the **default** reward (the 3 stage-2 PPO main runs `alt9_ppo_rs15_s0–2`,
reused as the default arm, stage-3 decision 3). Both at reward scale 1/15 (stage-3 decision 4 =
stage-2 decision 9). Plus a zero-shot 1-1 → 1-2 evaluation of the shaped finals (stage 4). Runs by
Alon; this record and the recomputation by Baruh (agent). With the DDQN arm
([`2026-11-22_main-gtx1080`](../2026-11-22_main-gtx1080/README.md)) stage 3 is complete on both
algorithms.

| Field | Value |
|---|---|
| Stage | `stage-3-reward-shaping` |
| Author | runs: Alon (node); record and analysis: Baruh (agent) |
| Date | shaped runs 2026-11-23 20:53:12 – 22:00:05 UTC, one at a time; stage 4 22:00:12 – 22:05:55 UTC (`summary.json`). Default arm: runs 2026-11-21 15:58 UTC onward (`started_at`), stage-2 record 2026-11-22 |
| Git commit | shaped runs and stage 4: `200f1a6` (`main` after #5–#12, incl. the MIOpen fix #11); default arm: `0a9ef5d` (`summary.json` `git`). Analysis: branch `baruh/report-update` from `main` `2ffdcb3` |
| Machine | Alon's node, AMD RX 7900 XTX, ROCm/HIP 7.16.26385, torch 2.14.0+rocm10.1.0, Python 3.14.3, SB3 2.9.2, gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1 (`versions` / `device` of each `summary.json`) |
| Config | `config` block of each `summary.json` (in `node/`). **Identical between the arms except the reward** (checked key by key: `run.reward`, `env.reward`, `reward.*`, `run.run_name`; the shaped runs also log `cpu.*`, `run.torch_threads`, `run.fast_cores`, which the older code did not record). Both: 8 envs × 128 steps, minibatch 256, 4 epochs, lr 2.5e-4 linear to 0, clip 0.1, entropy 0.01, value 0.5, grad clip 0.5, γ 0.99, GAE λ 0.95, `--reward-scale 0.06666666666666667`, `--fast-layers`, `--fused-adam`, eval every 50k (10 episodes, seed 1000, ε 0.05, mixed starts ≤ 30, cap 2,000 steps) |
| Shaped reward | `ShapingConfig` defaults (stage-3 decision 2), as in the DDQN arm: progress 1.0 × clip(Δx, ±5 px), completion +500, death −100, stall −0.1 per frame after 240 frames without a new best x, time −0.01 per frame |
| Seeds | 0, 1, 2 per arm |
| Total steps per seed | 1,000,448 (977 rollouts, 3,908 SB3 updates) |
| Wall time | shaped 1,356.3 / 1,339.0 / 1,307.9 s (841.8 / 841.4 / 863.1 train steps/s); default 1,548.5 / 1,560.8 / 2,383.7 s (726.3 / 731.0 / 479.3). Different commits (#5 is in the shaped runs), so speed is not a reward effect |
| Heavy outputs | Alon's node (checkpoints incl. eval points, kept there for the videos). Comms branch: `alon/compute/results/to-baruh/2026-11-24_stage3-shaped-ppo/` (`origin/comms` = `f219688`), incl. `metrics.csv.gz` and `logs/`, not copied here |

## Command
Job files `baruh/comms/to-compute/2026-11-23T1930_ppo_shaped_rs15_1-1_s{0,1,2}.md` (comms), with
Alon's one change: `--reward-scale 0.06666666666666667` instead of `0.0666667`, the exact value the
default arm used (his message 2026-11-23T2255).
```
python -u public/project/scripts/train_ppo.py --out {out} --run-name ppo_shaped_rs15_1-1_s<s> --seed <s> \
  --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 \
  --fast-layers --fused-adam --device cuda --reward-scale 0.06666666666666667 --reward shaped
python -u public/project/scripts/eval_generalization.py --out {out} \
  --checkpoint <ppo_shaped_rs15_1-1_s0>/out/checkpoint_final.zip --label ppo_shaped_rs15_1-1_s0  (… s1, s2) \
  --levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both --reference random --device cuda
```
Analysis (numpy only, from the repo root):
```
python public/experiments/stage-3-reward-shaping/2026-11-24_node-ppo/analysis/stage3_ppo_stats.py
```

## Question
With PPO at reward scale 1/15 and everything else fixed, does the shaped reward raise the 1-1 score
(mean max_x over the last 3 eval points, 30 episodes) or the completion rate, does it cause reward
hacking or a collapse, and does it change the zero-shot transfer to 1-2?

## Files
- `node/ppo_shaped_rs15_1-1_s{0,1,2}/`: `eval.csv`, `summary.json`, `progress.csv.gz` (SB3 log),
  copied unchanged from the comms folder. (The folder is not called `runs/`, which `.gitignore` excludes.)
- `stage4-shaped-ppo/`: `eval_levels.csv`, `metrics.csv`, `summary.json` of the stage-4 job
  `s4_ppo_shaped_rs15_s012`, copied unchanged.
- `analysis/`: `stage3_ppo_stats.py`, `scores.csv` (one row per run), `stage4.csv` (one row per
  checkpoint, mode and level), `stats.json` (everything below, incl. the CIs and checks).
- Default-arm inputs, read in place: `alon/compute/results/to-baruh/2026-11-22_stage2-decisions/alt9_ppo_rs15_s{0,1,2}/`
  (on `main`); stage 4 of the default finals and the fixed-action reference:
  `public/experiments/stage-4-generalization/2026-11-22_node-stage4/node/`.

Bootstrap: B = 10,000, percentile, a fresh `np.random.default_rng(0)` per interval. With n = 3 there
are only 10 distinct resampled means, so the CIs are crude.

## Results

### 1. Stage 3 on 1-1
| Seed | Shaped | Default | Shaped − default |
|---|---|---|---|
| 0 | 1,008.4 | 636.3 | +372.1 |
| 1 | 669.2 | 1,028.7 | −359.5 |
| 2 | 666.2 | 714.6 | −48.4 |
| **Mean ± std** | **781.3 ± 196.7** | **793.2 ± 207.7** | **−11.9** |
| 95% CI | [666.2, 1,008.4] | [636.3, 1,028.7] | paired by seed [−359.5, +372.1]; unpaired [−256.8, +232.9] |

- **No detectable difference with 3 seeds per arm:** −11.9, shaped ahead on 1 of 3 seeds, and the
  seed-by-seed differences change sign. Every score equals `summary.json` `final_eval` (checked).
- **Size of the noise:** the pooled within-arm SD is 202.3, so the SD of a difference of two 3-run
  means is 165.2; the observed gap is −0.07 of it. As for DDQN, only effects of roughly 250–330 or more
  would be detectable with 3 seeds.
- **Curves:** the shaped seed mean is ahead at 7 of 20 eval points (50k, 100k, 150k, 300k, 350k,
  400k, 700k) (`stats.json` `curves`).
- **Completions:** 0 of 200 eval episodes per run in both arms (all 20 points), so 0 of 90 in the final
  window. **Training flags** (`totals.flag_gets`): shaped 11 / 10 / 4, default 3 / 5 / 4.
- **No collapse:** minimum entropy over all logged updates 0.313 / 0.352 / 0.332 nats (shaped) vs
  0.350 / 0.455 / 0.384 (default; uniform over 2 actions: 0.69); 0 updates below 0.1 in all six runs;
  max approximate KL 0.020 / 0.017 / 0.013 (shaped) vs 0.015 / 0.037 / 0.014 (clip range 0.1).
- **No reward hacking flagged:** `hacking.run_flags` is empty in all six runs. Episode-level flag
  counts per run are in `scores.csv` (`hack_episode_flag_counts`; heuristics, not re-tuned).

### 2. Stage 4, zero-shot 1-1 → 1-2 (final checkpoints, 30 episodes per level)
| Group | 1-1 (s0 / s1 / s2) | 1-1 mean ± std | 1-2 (s0 / s1 / s2) | 1-2 mean ± std | Ratio | 1-2 − random | 1-2 episodes = right+jump |
|---|---|---|---|---|---|---|---|
| Shaped, top action + ε | 908.4 / 611.1 / 595.6 | 705.0 ± 176.3 | 398.3 / 390.6 / 376.1 | 388.3 ± 11.3 | 0.55 | −259.9 | 24 / 30 / 18 |
| Default, top action + ε | 542.3 / 1,111.3 / 607.9 | 753.8 ± 311.3 | 390.7 / 390.6 / 390.0 | 390.4 ± 0.4 | 0.52 | −257.8 | 29 / 30 / 27 |
| Shaped, sampled | 875.6 / 799.3 / 847.5 | 840.8 ± 38.6 | 612.4 / 502.6 / 559.6 | 558.2 ± 54.9 | 0.66 | −90.0 | 5 / 6 / 5 |
| Default, sampled | 791.0 / 937.2 / 831.9 | 853.4 ± 75.5 | 636.6 / 504.7 / 579.1 | 573.5 ± 66.1 | 0.67 | −74.7 | 4 / 9 / 5 |
| Random (2 actions) | | 844.6 | | 648.2 | 0.77 | 0 | |

- **Every group is below random play on 1-2**, and no episode reaches a flag on either level.
- **Top-action PPO plays "always right + jump" on 1-2** in 72 of 90 episodes with the shaped reward
  (24 / 30 / 18) and 86 of 90 with the default one: same max_x and length as the fixed-action
  reference episode. On 1-1 the shaped finals match it in 7 / 18 / 19 of 30 episodes (default 23 / 3 / 18).
- **Shaped − default:** top action 1-1 −48.8 (paired CI [−500.2, +366.1]), 1-2 −2.1 ([−13.9, +7.6]);
  sampled 1-1 −12.6 ([−137.9, +84.6]), 1-2 −15.3 (paired [−24.2, −2.1], unpaired [−95.8, +65.3]).
  The sampled 1-2 values are lower on all 3 seeds but by 2–24 px, far inside the seed spread of
  either arm (SD 54.9 and 66.1): no detectable difference in transfer with 3 seeds.
- Share of 1-2 episodes ending before x = 200 (the first Goomba pair): 0.53 top action, 0.34 sampled
  (default 0.53 / 0.30). Checks: the random reference is episode-for-episode identical to the node
  stage-4 job (`stats.json`).

## Notes
1. **Verdict for stage 3, PPO arm:** no detectable difference between the rewards with 3 seeds
   (781.3 ± 196.7 vs 793.2 ± 207.7), no collapse, no reward hacking flagged, no change in transfer.
   Together with the DDQN arm (832.8 ± 224.3 vs 1,018.2 ± 115.2, also within the noise), shaping gives
   no detectable gain on either algorithm. The default reward is carried forward (tuning, stage 4).
2. **Not independent samples.** The two arms ran different code (`0a9ef5d` vs `200f1a6`, same
   algorithm and settings) and share seeds 0–2, so they start from the same initial weights; the
   reward differs from the first step. Over Alon's 13 same-setting DDQN runs (reruns that share a seed
   and their early training) he sees no seed effect (intraclass correlation ≈ 0, within-seed SD 198),
   but 3 seeds cannot rule one out. Both the paired and the unpaired CI are given for that reason;
   both cover 0.
3. The shaped runs reached the flag more often in **training** (25 vs 12 in total), but never in an
   evaluation. With the shaped reward the +500 bonus enters PPO's return; whether this is a real
   behavioural difference would need more seeds or the videos.
4. The node checkpoints stay on the node for the videos; nothing heavy is copied here.
