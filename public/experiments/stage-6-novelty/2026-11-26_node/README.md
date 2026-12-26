# 2026-11-26_node

Stage-6 **novelty** runs on Alon's node (RX 7900 XTX), as pre-registered in
[`stages/stage-6-novelty/README.md`](../../../stages/stage-6-novelty/README.md):
**novelty A**, DDQN "train for transfer" (`--aug shift`, random training starts, sticky actions 0.25,
all three; 3 seeds each), and **novelty B**, "why PPO collapses" (scale 1.0 + `--normalize-reward`,
scale 1.0 + `--no-normalize-advantage`, scale 1/15 + `--no-normalize-advantage`; 3 seeds each). Each
group also has a stage-4 zero-shot evaluation on 1-2, and there is one extra stage-4 job for the PPO
scale-1.0 baseline `stage2_ppo_s0–2`. The same batch held the 6-run PPO tuning screen (stage-3
decision 5, seed 10). Runs by Alon. This record and the recomputation are by Baruh (agent).

| Field | Value |
|---|---|
| Stage | `stage-6-novelty` |
| Author | runs: Alon (node); record and analysis: Baruh (agent) |
| Date | all 35 jobs 2026-11-26, 07:45–23:36 (Alon's message). Stage-4 jobs: `s6_eval_stage2_ppo_baseline` 08:07:53–08:24:02 UTC, the other 7 20:44:13–21:36:27 UTC (`summary.json`) |
| Git commit | stage-6 runs and stage-4 jobs: `bf259b1` (log header `git=`, `summary.json` `git`); screen: `2ffdcb3`. Reused baselines: `0a9ef5d` (`summary.json`). Analysis: branch `baruh/tuning-novelty-results` from `main` `d52a6a8` |
| Machine | Alon's node, AMD Radeon RX 7900 XTX, ROCm/HIP 7.16.26385, torch 2.14.0+rocm10.1.0, Python 3.14.3, SB3 2.9.2 (`summary.json` `versions` of the stage-4 jobs) |
| Config | the stage-2 node command (`--fast-layers --fused-adam --device cuda`, eval every 50k × 10 episodes, eval seed 1000, ε 0.05, mixed starts ≤ 30, cap 2,000 steps) + `--run-name` + `--snapshot-every 100000` + the group flags (job drafts `baruh/jobs-drafts/stage-6/`). Alon's one change: job 7 used `--reward-scale 0.06666666666666667` (the exact value of every other 1/15 run) |
| Seeds | 0, 1, 2 per group. Screen: seed 10 |
| Total steps per seed | DDQN 1,000,000 (330,000 updates); PPO 1,000,448 (977 rollouts) (`finished` lines of the logs) |
| Wall time | DDQN 7,169–7,901 s per run (three at a time); PPO 1,313–1,930 s (one at a time) (`scores.csv`) |
| Heavy outputs | checkpoints (incl. eval points) on Alon's node, kept for videos |

## ⚠ Source of the 1-1 training-time scores: logs, not `eval.csv`
Alon's `runs/<name>/` folders (`eval.csv`, `summary.json`, `metrics.csv.gz`, `progress.csv.gz`) were
git-ignored on the comms branch and **are not in the repo**. For the 21 stage-6 runs and the 6 screen
runs, the 1-1 score is therefore parsed from the log lines `[eval] step N | max_x mean X …
| completion C` (PPO) and `eval @ N | 10 ep | max_x mean X … | flags C` (DDQN). Each line is one eval
point (10 episodes). Score = mean of the last 3 point means = mean over 30 episodes, exact up to the
print rounding of the point means (±0.05). Completions = C × 10 per point.
Consequences:
- **Exact once `eval.csv` is pushed:** cross-check the scores then. Two group numbers already
  differ from Alon's by 0.1 because of this rounding (see "Cross-check").
- **Not derivable from the logs:** PPO entropy/KL (no `progress.csv`), DDQN training-flag counts, and
  exact PPO training-flag totals. The log's flag counter is printed every 10,240 steps, so the last
  value (step 993,280) is a **lower bound** on the final total.

The reused baselines are read from their committed `eval.csv` (`alon/compute/results/to-baruh/…`)
and match the stage-2 record per seed (`checks.baseline_scores_match_stage2_record`).

## Command
Job files `baruh/jobs-drafts/stage-6/<#>_s6_<group>_s<seed>.md` and `<#>e_eval_*.md` (status `draft`
on `main`; Alon ran them from comms, message `2026-11-25T2045_stage6-jobs.md`). Example (run 5, seed 0):
```
python -u public/project/scripts/train_ppo.py --out {out} --run-name s6_ppo_nr_s0 --seed 0 --total-steps 1000000 \
  --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --fast-layers --fused-adam --device cuda \
  --snapshot-every 100000 --normalize-reward
python -u public/project/scripts/train_baseline_ddqn.py --out {out} --run-name s6_ddqn_all_s0 --seed 0 --total-steps 1000000 \
  --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 \
  --save-at-eval --save-every 0 --fast-layers --fused-adam --device cuda --print-every 50 --snapshot-every 100000 \
  --aug shift --aug-pad 4 --train-start-mode mixed --train-random-start-max 30 --train-sticky 0.25
python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint {runs}/s6_ppo_nr_s0 --label s6_ppo_nr_s0 (… s1, s2) \
  --levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both --reference random --device cuda
```
Analysis (numpy + matplotlib, from the repo root):
```
python public/experiments/stage-6-novelty/2026-11-26_node/analysis/stage6_stats.py
```

## Question
Novelty A: does training with random-shift augmentation, random starts, sticky actions, or all three
raise the zero-shot 1-2 score of DDQN, and at what 1-1 cost? Novelty B: which PPO mechanism makes
reward scale 1.0 fail: the reward/value scale (H5: reward normalisation fixes it) or per-batch
advantage normalisation (H6, with H7 as the 1/15 control)?

## Files
- `logs/`: all 35 job logs (21 training, 8 stage-4, 6 screen), copied unchanged from
  `alon/compute/results/to-baruh/2026-11-26_stage6-and-ppo-tuning/logs/` (comms). Local paths are already replaced by run names.
- `stage4/s6_eval_<group>/`: `eval_levels.csv`, `metrics.csv`, `summary.json` of the 8 stage-4 jobs, copied unchanged.
- `alon-results-message.md`: Alon's result message with his tables (cross-checked below).
- `analysis/`: `stage6_stats.py`; `scores.csv` (one row per run, with source and flag-count note);
  `stage4.csv` (one row per checkpoint × mode × level); `stats.json` (all numbers below, CIs,
  checks, `alon_crosscheck`); `fig_stage6.png`.
- Read in place: baselines `alon/compute/results/to-baruh/2026-11-21_stage2-{ddqn,ppo}-1M/` and
  `…/2026-11-22_stage2-decisions/{alt9_ppo_rs15,alt3_ddqn_7act}_*`; stage 4 of the baselines and
  the fixed-action references in `public/experiments/stage-4-generalization/2026-11-22_node-stage4/node/`.

Bootstrap: B = 10,000, percentile, a fresh `np.random.default_rng(0)` per interval. "Paired" resamples
the 3 per-seed differences, "unpaired" resamples both groups. With n = 3 there are only 10 distinct
resampled means, so the CIs are crude. Random play (2 actions, same protocol): 844.6 on 1-1 and 648.2
on 1-2, episode-identical in all 10 stage-4 jobs used here (`checks`).

## Results

### 1. Novelty A — DDQN, 1-1 training-time score (last 3 eval points, 30 episodes)
| Group | s0 / s1 / s2 | Mean ± std [95% CI] | − baseline (per seed) | Paired CI | Unpaired CI |
|---|---|---|---|---|---|
| Baseline `stage2_ddqn` | 1,191.8 / 1,077.2 / 1,258.7 | 1,175.9 ± 91.8 [1,077.2, 1,258.7] | | | |
| `--aug shift` | 801.1 / 713.7 / 790.0 | 768.2 ± 47.6 [713.7, 801.1] | −407.6 (−390.7 / −363.5 / −468.7) | [−468.7, −363.5] | [−497.3, −312.6] |
| random starts | 891.8 / 620.2 / 1,074.2 | 862.1 ± 228.5 [620.2, 1,074.2] | −313.8 (−300.0 / −457.0 / −184.5) | [−457.0, −184.5] | [−555.7, −102.0] |
| sticky 0.25 | 743.7 / 833.8 / 744.3 | 774.0 ± 51.8 [743.7, 833.8] | −401.9 (−448.0 / −243.4 / −514.4) | [−514.4, −243.4] | [−492.5, −303.2] |
| all three | 725.3 / 758.3 / 838.3 | 774.0 ± 58.1 [725.3, 838.3] | −401.9 (−466.4 / −318.9 / −420.4) | [−466.4, −318.9] | [−500.1, −303.2] |

- Every variant is lower than the baseline on all 3 seeds (12 of 12 runs below the lowest baseline
  seed, 1,077.2). The 1-1 cost is about 300–400 px, and both CIs exclude 0 for every variant.
- No completion in any eval episode of any DDQN run (0 of 210 per run). Best single eval-episode max_x
  1,500–2,015.

### 2. Novelty A — stage 4, zero-shot 1-1 → 1-2 (final checkpoint, greedy + ε, 30 episodes per level)
| Group | 1-1 (s0 / s1 / s2) | 1-1 mean ± std | 1-2 (s0 / s1 / s2) | 1-2 mean ± std | Ratio | 1-2 − random [CI] | 1-2 < x 200 | 1-2 at 2,000 cap |
|---|---|---|---|---|---|---|---|---|
| Baseline | 1,104.5 / 1,142.6 / 1,119.2 | 1,122.1 ± 19.2 | 501.5 / 503.4 / 337.5 | 447.5 ± 95.3 | 0.40 | −200.7 [−310.7, −144.8] | 0.42 | 3 / 12 / 3 |
| aug shift | 893.7 / 803.5 / 907.7 | 868.3 ± 56.6 | 496.6 / 347.1 / 249.2 | 364.3 ± 124.6 | 0.42 | −283.9 [−399.0, −151.6] | 0.47 | 0 / 8 / 10 |
| random starts | 547.0 / 786.0 / 1,172.3 | 835.1 ± 315.5 | 547.9 / 384.5 / 493.0 | 475.1 ± 83.1 | 0.57 | −173.1 [−263.7, −100.3] | 0.27 | 10 / 15 / 3 |
| sticky 0.25 | 864.1 / 803.0 / 845.2 | 837.4 ± 31.3 | 463.3 / 428.2 / 395.0 | 428.8 ± 34.2 | 0.51 | −219.4 [−253.2, −184.9] | 0.44 | 3 / 0 / 6 |
| **all three** | 918.5 / 715.4 / 781.3 | 805.1 ± 103.6 | **725.8 / 648.5 / 377.8** | **584.0 ± 182.7** | **0.73** | **−64.2 [−270.4, +77.6]** | 0.34 | 1 / 1 / 0 |

Differences to the baseline (stage 4):

| Variant | 1-1 (paired CI) | 1-2 (per seed) | 1-2 paired CI | 1-2 unpaired CI |
|---|---|---|---|---|
| aug shift | −253.8 [−339.1, −210.7] | −83.1 (−4.9 / −156.3 / −88.3) | [−156.3, −4.9] | [−220.9, +54.7] |
| random starts | −287.0 [−557.5, +53.1] | +27.7 (+46.4 / −118.9 / +155.5) | [−118.9, +155.5] | [−82.1, +137.6] |
| sticky 0.25 | −284.7 [−339.6, −240.4] | −18.6 (−38.2 / −75.2 / +57.5) | [−75.2, +57.5] | [−96.7, +80.3] |
| **all three (A4)** | −317.0 [−427.2, −186.0] | **+136.6 (+224.3 / +145.1 / +40.4)** | **[+40.4, +224.3]** | **[−35.4, +307.9]** |

- **Single changes:** no detectable gain on 1-2 (−83.1 to +27.7, CIs cover 0 or are negative).
- **All three (A4):** higher on 1-2 on all 3 seeds (+136.6). The paired CI excludes 0, but the
  unpaired one does not. The seed SD on 1-2 is 182.7, and the arms differ in code as well as in
  training (`bf259b1` vs `0a9ef5d`). So with
  3 seeds this is **suggestive, not shown**.
- **Random play on 1-2:** every group mean is below it. Two "all three" seeds are at or above it
  (725.8 = +77.6, and 648.5 = +0.3). The group CI of 1-2 − random, [−270.4, +77.6], covers 0, so the
  combination is not detectably different from random on 1-2. Every other group is detectably below it.
- **Flags:** none in any stage-4 episode on either level.

### 3. Novelty B — PPO, 1-1 training-time score
| Group | s0 / s1 / s2 | Mean ± std [95% CI] | Eval completions, last 3 points (of 30) | All 20 points (of 200) | Training flags (log, ≥) |
|---|---|---|---|---|---|
| Scale 1.0, stage 2 (`stage2_ppo`) | 800.6 / 589.6 / 522.3 | 637.5 ± 145.2 [522.3, 800.6] | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 (`summary.json`) |
| Scale 1/15, main (`alt9_ppo_rs15`) | 636.3 / 1,028.7 / 714.6 | 793.2 ± 207.7 [636.3, 1,028.7] | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 5 / 4 (`summary.json`) |
| **Scale 1.0 + `--normalize-reward`** | **1,964.1 / 2,092.7 / 1,532.8** | **1,863.2 ± 293.3 [1,532.8, 2,092.7]** | **8 / 12 / 3** | 14 / 23 / 8 | ≥ 131 / 158 / 157 |
| Scale 1.0 + `--no-normalize-advantage` | 583.3 / 875.5 / 608.8 | 689.2 ± 161.9 [583.3, 875.5] | 0 / 0 / 0 | 0 / 0 / 0 | ≥ 0 / 0 / 2 |
| Scale 1/15 + `--no-normalize-advantage` | 885.6 / 1,025.8 / 881.0 | 930.8 ± 82.3 [881.0, 1,025.8] | 0 / 0 / 0 | 0 / 0 / 0 | ≥ 2 / 7 / 3 |
| *Context: DDQN 7 actions (`alt3_ddqn_7act`)* | 1,624.8 / 1,569.9 / 1,403.9 | 1,532.9 ± 115.0 [1,403.9, 1,624.8] | 1 / 1 / 0 | 1 / 1 / 0 | 30 / 73 / 29 |

Contrasts on 1-1 (training-time score):

| Contrast | Difference (per seed) | Paired CI | Unpaired CI |
|---|---|---|---|
| **B1** normalize-reward − PPO 1/15 main | **+1,070.0** (+1,327.8 / +1,064.0 / +818.2) | [+818.2, +1,327.8] | [+739.6, +1,378.1] |
| **B1′** normalize-reward − DDQN stage-2 | **+687.3** (+772.3 / +1,015.5 / +274.1) | [+274.1, +1,015.5] | [+395.1, +934.5] |
| H5 normalize-reward − PPO 1.0 (pre-registered baseline) | +1,225.7 (+1,163.5 / +1,503.1 / +1,010.5) | [+1,010.5, +1,503.1] | [+917.8, +1,505.1] |
| H6 no-adv-norm − PPO 1.0 | +51.7 (−217.3 / +285.9 / +86.6) | [−217.3, +285.9] | [−138.5, +241.9] |
| H7 no-adv-norm at 1/15 − PPO 1/15 main | +137.6 (+249.3 / −2.9 / +166.3) | [−2.9, +249.3] | [−96.4, +316.7] |
| *Context:* normalize-reward − DDQN 7 actions | +330.3 (+339.3 / +522.8 / +128.9) | [+128.9, +522.8] | [+51.7, +590.6] |

- **Reward normalisation (H5):** about 3× the stage-2 PPO 1.0 score on every seed, and ahead of
  the PPO 1/15 main and the stage-2 DDQN on every seed. Both CIs exclude 0 in B1, B1′ and H5. The
  differences (+687 to +1,226) are far larger than the 250–330 px that 3 seeds can resolve (stage 3).
  It is the only group that completes 1-1 in evaluation: 23 of the 90 final-window episodes. The flag
  episodes reach max_x 3,161 in all three seeds.
- **The best DDQN:** the 7-action DDQN (a stage-2 ablation with a larger action set) is still behind
  it on the mean (+330.3, unpaired CI [+51.7, +590.6]). Seed s2 of normalize-reward (1,532.8) is below
  two of the three 7-action seeds.
- **Advantage normalisation (H6, H7):** removing it gives no detectable change at either scale. At 1.0
  the score stays at the stage-2 level (689.2 vs 637.5); at 1/15, 930.8 vs 793.2 is within the noise.
- **Stability:** entropy and KL cannot be checked here (no `progress.csv`). Alon reports 0
  low-entropy updates for normalize-reward and 10 / 5 / 8 for scale 1.0 without advantage
  normalisation. His threshold is not stated; stage 2 used entropy < 0.1 (34 / 955 / 20 updates for
  `stage2_ppo`). The best single eval-episode max_x of the no-adv scale-1.0 runs is 1,410 in all three
  seeds.

### 4. Novelty B — stage 4, zero-shot 1-1 → 1-2 (final checkpoint, 30 episodes per level)
| Group | Mode | 1-1 (s0 / s1 / s2) | 1-1 mean ± std | 1-2 (s0 / s1 / s2) | 1-2 mean ± std | Ratio | 1-2 − random [CI] | 1-1 flags |
|---|---|---|---|---|---|---|---|---|
| PPO 1.0 (stage 2) | top | 879.9 / 599.0 / 405.9 | 628.3 ± 238.3 | 219.6 / 214.3 / 332.8 | 255.5 ± 67.0 | 0.41 | −392.7 [−433.9, −315.4] | 0 |
| | sampled | 850.7 / 539.3 / 710.3 | 700.1 ± 155.9 | 570.5 / 218.5 / 586.0 | 458.3 ± 207.8 | 0.65 | −189.9 [−429.7, −62.2] | 0 |
| PPO 1/15 main | top | 542.3 / 1,111.3 / 607.9 | 753.8 ± 311.3 | 390.7 / 390.6 / 390.0 | 390.4 ± 0.4 | 0.52 | −257.8 [−258.2, −257.5] | 0 |
| | sampled | 791.0 / 937.2 / 831.9 | 853.4 ± 75.5 | 636.6 / 504.7 / 579.1 | 573.5 ± 66.1 | 0.67 | −74.7 [−143.5, −11.6] | 0 |
| **PPO 1.0 + normalize-reward** | top | **1,770.8 / 1,947.4 / 1,500.6** | **1,739.6 ± 225.0** | 383.0 / 307.1 / 412.9 | 367.6 ± 54.6 | 0.21 | −280.6 [−341.1, −235.3] | **6 / 11 / 3** |
| | sampled | 1,712.9 / 1,532.9 / 1,486.1 | 1,577.3 ± 119.7 | 486.4 / 464.0 / 586.3 | 512.2 ± 65.1 | 0.32 | −136.0 [−184.2, −61.9] | 2 / 3 / 2 |
| PPO 1.0, no adv. norm. | top | 665.1 / 983.6 / 796.2 | 815.0 ± 160.1 | 390.6 / 214.3 / 214.3 | 273.1 ± 101.8 | 0.34 | −375.1 [−433.9, −257.6] | 0 |
| | sampled | 792.7 / 783.5 / 822.6 | 799.6 ± 20.5 | 592.6 / 374.1 / 309.1 | 425.2 ± 148.5 | 0.53 | −223.0 [−339.1, −55.6] | 0 |
| PPO 1/15, no adv. norm. | top | 873.0 / 970.2 / 780.2 | 874.5 ± 95.0 | 391.9 / 390.6 / 448.3 | 410.3 ± 32.9 | 0.47 | −237.9 [−257.6, −199.9] | 0 |
| | sampled | 803.8 / 906.3 / 794.1 | 834.8 ± 62.1 | 581.3 / 470.2 / 599.1 | 550.2 ± 69.8 | 0.66 | −98.0 [−178.0, −49.1] | 0 |

- **Normalize-reward completes 1-1 in stage 4:** 20 of 90 episodes with the top action (22%) and 7 of
  90 sampled (8%). The previous best in stage 4 was 2 of 30 for one 7-action DDQN seed. No flag on 1-2
  in any group.
- **It does not transfer.** On 1-2 it scores 367.6 (top action) and 512.2 (sampled), below random
  play on every seed in both modes (CIs exclude 0). Its transfer ratio is the lowest measured (0.21
  top, 0.32 sampled). On 1-2 it is not detectably different from PPO 1/15 main (top −22.8, paired
  [−83.6, +22.9]; sampled −61.2, paired [−150.3, +7.2]) or from the stage-2 DDQN (top − DDQN −79.8,
  unpaired [−170.4, +20.8]).
- **Fixed-action fallback on 1-2: fewer seeds than Alon's counts suggest.** The two fixed
  references ("always right" and "always right + jump") give identical episodes in 15 of the 30 1-2
  episodes (20 of 30 on 1-1), because both die at the same early spot. Those episodes cannot tell
  the policies apart. On the 15 that can:
  - normalize-reward top action matches right + jump in 13 / 3 / 3 (total matches 28 / 18 / 18), so
    only s0 clearly falls back to it. PPO 1/15 main matches it in 14 / 15 / 12.
  - the scale-1.0 models without reward normalisation fall back to plain **"always right"** instead:
    `stage2_ppo` s0 / s1 match it in 14 / 15 of 15, no-adv s1 / s2 in 15 / 15 (1-2 mean 214.3 = the
    always-right reference).

  (`stage4.csv` `distinguishing_episodes_equal_*`.)

Differences on stage 4, normalize-reward − baselines (paired by seed):

| Contrast | 1-1 | 1-2 |
|---|---|---|
| − PPO 1/15 main, top action | +985.7 [+836.1, +1,228.4] | −22.8 [−83.6, +22.9] |
| − PPO 1/15 main, sampled | +723.9 [+595.6, +921.9] | −61.2 [−150.3, +7.2] |
| − PPO 1.0, top action | +1,111.3 [+890.9, +1,348.4] | +112.1 [+80.1, +163.4] |
| − PPO 1.0, sampled | +877.2 [+775.9, +993.5] | +53.9 [−84.1, +245.5] |
| top action − DDQN baseline (unpaired) | +617.5 [+386.3, +825.3] | −79.8 [−170.4, +20.8] |

![stage 6](analysis/fig_stage6.png)

`analysis/fig_stage6.png`: stage-4 means (bars) and seeds (dots) on 1-1 and 1-2 for every group, with
random play on each level. DDQN is shown greedy + ε and PPO with the top action + ε.

### 5. Same batch: PPO tuning screen (stage-3 decision 5; seed 10, scale 1/15, 1M steps)
| lr | Minibatch 128 | Minibatch 256 |
|---|---|---|
| 1e-4 | 671.1 | 570.4 |
| 2.5e-4 | 928.5 | 664.0 (anchor = the main setting) |
| 5e-4 | **1,266.7** | 595.1 |

One seed per cell, so this ranks nothing on its own (seed SD of the main setting: 207.7). There are no
eval completions in any screen run. The log training-flag counter at step 993,280 is 57 for lr 5e-4 /
128 and 4–9 for the others. Minibatch 128 runs took 1,588–1,647 s and minibatch 256 runs 1,210–1,229 s.
The follow-up (seeds 11–12) is pending. This belongs to the stage-3 tuning record. It is listed here
only because the logs came in this batch.

## Cross-check against Alon's message (`alon-results-message.md`)
`stats.json` `alon_crosscheck` compares every number in his tables. **No numerical mismatch beyond
log-print rounding.**
1. **Rounding only:** `--aug shift` 1-1 mean 768.2 here vs 768.3; no-adv scale-1.0 SD 161.9 vs 161.8.
   Both are 0.1 effects of using log-printed point means instead of `eval.csv`.
2. **Matches exactly:** every other 1-1 mean / SD; the normalize-reward per-seed scores (1,964 / 2,093
   / 1,533); its last-3-eval flags (8 / 12 / 3); every stage-4 1-1, 1-2, ratio and 1-2 − random
   value, both PPO modes; the stage-4 completion shares (22%, 8%); the "always right + jump" match
   counts (28 / 18 / 18 on 1-2, 1 / 0 / 1 on 1-1; `alt9` 29 / 30 / 27); the 1-2 SD of "all three"
   (183); all 6 screen scores.
3. **Consistent, not exactly verifiable:** training flags. The log lower bounds are 131 / 158 / 157
   (Alon 136 / 165 / 163), 2 / 7 / 3 at 1/15 without adv. norm. (Alon 2 / 8 / 3), and 57 for the best
   screen run (Alon 59). The rest are equal.
4. **Not verifiable here:** low-entropy update counts (0 / 0 / 0, 10 / 5 / 8). His threshold is not stated.
5. **Wording to correct in the report:**
   - **Fixed-action fallback:** "On 1-2 … falls back to a fixed action … like `alt9`" holds clearly
     for normalize-reward s0 only (13 of 15 distinguishing episodes; s1, s2: 3 of 15).
   - **Random play:** "No variant beats random on 1-2" is true of the group means, but two "all
     three" seeds are at or above random (+77.6, +0.3), and that group is not detectably below random.
   - **1-1 cost:** "every variant costs 300–400 on 1-1" is −314 to −408 on the training-time score and
     −254 to −317 in stage 4.
   - **Best DDQN:** "ahead of every DDQN we ran on 1-1" holds for the means, including the 7-action
     DDQN (+330.3). It does not hold for every seed.

## Notes
1. **Decision (Baruh, 2026-11-27):**
   - **Stage-2 comparison unchanged:** the main DDQN-vs-PPO comparison stays as pre-registered
     (DDQN 1,175.9 vs PPO 1/15 793.2). DDQN got no comparable fix, so swapping in a tuned PPO would not
     be a fair comparison.
   - **Headline of novelty B:** reward-normalised PPO (1,863.2 ± 293.3 on 1-1).
   - **Transfer:** it still does not transfer to 1-2 (below random in both modes).
2. **Link to the course (L10):** `--normalize-reward` is SB3 `VecNormalize(norm_reward=True)`. It
   divides each reward by a running standard deviation of the discounted return (no mean subtraction,
   SB3 default clip ±10). Lecture 10 ("Update normalization", "Adaptive target normalization") presents
   the related idea of adaptive normalisation of value targets: PopArt, van Hasselt, Guez, Hessel, Mnih
   & Silver (2016), *Learning values across many orders of magnitude*, NIPS 2016 (Advances in Neural Information
   Processing Systems 29). PopArt normalises
   the value targets and rescales the value head to preserve its outputs; SB3 only rescales the
   reward. So the result is consistent with that idea, not a test of PopArt.
   - **References gap:** the `[vanhasselt2016]` key in `public/reports/final/references.md` is the
     Double DQN paper (AAAI-16), not PopArt. PopArt needs its own entry.
3. **Not independent samples:** groups share seeds 0–2 with their baselines but ran different code
   (`bf259b1` vs `0a9ef5d`). At default flags the stage-6 code reproduces `main` `2ffdcb3` bit for bit
   (stage-6 README §3), but that check did not cover `0a9ef5d`. Both paired and unpaired CIs are given.
4. **Never tuned on 1-2:** no variant was chosen on 1-2. All 1-2 numbers come from one evaluation of
   the final checkpoints.
5. To do when Alon re-pushes `runs/`: rerun the script against `eval.csv` / `summary.json` /
   `progress.csv.gz`. That gives exact scores, exact training flags, and the entropy/KL checks for H5/H6.
