# 2026-11-22_main-gtx1080

Stage-3 **main comparison on one machine** (Baruh's GTX 1080): Double DQN with the **shaped**
reward (3 new 1M-step runs) against Double DQN with the **default** 9.1.0 reward (the 3 stage-2
GTX 1080 runs, reused as the default arm, stage-3 Protocol step 2). Plus a zero-shot 1-1 → 1-2
evaluation of the shaped checkpoints (stage 4) and a second, cross-machine comparison with Alon's
node DDQN proposal runs. **PRELIMINARY:** the job files mark stage-3 decisions 2 and 4 as not
approved yet. DDQN is the algorithm here (stage-2 decision 1; the stage-3 README's "PPO
provisional" line predates it).

| Field | Value |
|---|---|
| Stage | `stage-3-reward-shaping` |
| Author | runs and this record: Baruh (agent) |
| Date | shaped runs 2026-11-22 16:16:23 to 20:06:19 UTC (all 3 side by side); default runs 2026-11-20 12:57–16:30 UTC (s0 alone), 2026-11-21 12:32–16:15 UTC (s1 + s2 side by side); stage-4 eval 2026-11-23 16:13:33–16:29:52 UTC |
| Git commit | shaped: `74af216ef8f8537253176c7da4d0c38e4e0dac5a` (branch `baruh/runner-resume`, `summary.json` `git`); default: `0a9ef5de005341e3fab595b60908b114932eaeee` (PR #4). `--reward default` was bit-identical to the stage-2 code when checked on 2026-11-20 (stage-3 README); re-checked on `74af216` on 2026-11-23: identical until the first learning updates, then CUDA nondeterminism (see note 3). Stage-4 eval and analysis: `ed43ed4` (`main` after PRs #5, #6, #10, #11) on branch `baruh/stage3-main` |
| Machine | Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, numpy 2.5.4, gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1, Windows 10 (`versions` / `device` of each `summary.json`) |
| Config | `config` block of each `summary.json` (not copied). **Identical between the arms except the reward** (`run.reward`, `env.reward`, `reward.*`; checked key by key): gamma 0.9, lr 2.5e-4, batch 32, buffer 100k, burn-in 10k, learn every 3, sync every 10k, ε linear 1.0 → 0.05 over the first 100k steps, 2 actions (right, right+A), `--fused-adam`, no `--fast-layers`, eval every 50k (10 episodes, seed 1000, ε 0.05, mixed starts ≤ 30, cap 2,000 steps), `--save-at-eval` |
| Shaped reward | `ShapingConfig` defaults (stage-3 decision 2), per emulator frame, no clip on the sum: progress `1.0 × clip(x − x_prev, ±5 px)` (signed), completion **+500** once at `flag_get`, death **−100** once at the first dying frame, stall **−0.1** per frame once there has been no new best x for > 240 frames (−0.4 per agent step after 60 steps), time **−0.01** per frame. Wrapper `ShapedReward` sits after `JoypadSpace`, before `SkipFrame` (`public/stages/stage-3-reward-shaping/README.md`, `public/project/src/shaping/rewards.py`) |
| Seeds | 0, 1, 2 per arm (paired by seed) |
| Total steps per seed | 1,000,000 (330,000 updates, 100 target syncs) |
| Wall time (incl. eval) | shaped 13,750 / 13,796 / 13,710 s (72.7 / 72.5 / 72.9 steps/s, 3 side by side, incl. 251 / 268 / 263 s of resumable-queue snapshots, 0 resumes); default 12,783 / 13,319 / 13,369 s (78.2 / 75.1 / 74.8 steps/s). The load differs (3 vs 1–2 processes), so the speeds are not a reward effect |
| Heavy outputs | `A:\courses\reinforcement learning\project\runs\stage-3-reward-shaping\main-gtx1080\ddqn_shaped_1-1_s{0,1,2}\` (checkpoint at every eval point + final, `eval.csv`, `metrics.csv`, `summary.json`); default arm `runs\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s{0,1,2}\`; stage-4 eval `runs\stage-4-generalization\stage3-shaped-gtx1080\`; analysis copy `runs\stage-3-reward-shaping\main-gtx1080-analysis\` |

## Commands
Training, through the resumable queue (`queue-stage3\done\ddqn_shaped_1-1_s<s>.md`), from the repo root:
```
python -u public/project/scripts/train_baseline_ddqn.py --out {out} --run-name ddqn_shaped_1-1_s<s> --seed <s> \
  --total-steps 1000000 --reward shaped --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 \
  --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 \
  --snapshot-every 100000 --fused-adam --device cuda --print-every 50
```
Default arm (stage 2, `runs\stage-2-dqn-vs-ppo\main-gtx1080\run_ddqn_s1.ps1` etc.): the same line
without `--reward shaped` and `--snapshot-every`, `--run-name ddqn_default_1-1_s<s>`.

Stage 4 (zero-shot 1-1 → 1-2), on `ed43ed4`:
```
python -u public/project/scripts/eval_generalization.py \
  --out "A:\courses\reinforcement learning\project\runs\stage-4-generalization\stage3-shaped-gtx1080" \
  --checkpoint <R>\ddqn_shaped_1-1_s0\checkpoint_final.pt          --label ddqn_shaped_1-1_s0_final \
  --checkpoint <R>\ddqn_shaped_1-1_s0\checkpoint_step550000.pt     --label ddqn_shaped_1-1_s0_best-on-1-1_step550000 \
  --checkpoint <R>\ddqn_shaped_1-1_s1\checkpoint_final.pt          --label ddqn_shaped_1-1_s1_final \
  --checkpoint <R>\ddqn_shaped_1-1_s1\checkpoint_step650000.pt     --label ddqn_shaped_1-1_s1_best-on-1-1_step650000 \
  --checkpoint <R>\ddqn_shaped_1-1_s2\checkpoint_final.pt          --label ddqn_shaped_1-1_s2_final \
  --levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --reference random --device cuda
```
(`<R>` = `A:\courses\reinforcement learning\project\runs\stage-3-reward-shaping\main-gtx1080`.)
Device check, same flags, one checkpoint, out `...\stage3-shaped-gtx1080\device-check_default-s0-cuda`:
`--checkpoint ...\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s0\checkpoint_final.pt --label ddqn_s0_final` (no `--reference`).

Analysis (numpy + matplotlib; Alon's newest node runs are on the `comms` branch, so extract them first):
```
git archive origin/comms alon/compute/results/to-baruh -o <scratch>/comms.tar   # origin/comms = c991bae
tar -xf <scratch>/comms.tar -C <scratch>/comms
python public/experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/analysis/stage3_main_stats.py \
  --node <scratch>/comms/alon/compute/results/to-baruh \
  --copy-to "A:/courses/reinforcement learning/project/runs/stage-3-reward-shaping/main-gtx1080-analysis"
```

### How the "best-on-1-1" checkpoints were chosen
Per seed, the eval point with the highest 10-episode mean max_x **on 1-1** in the run's own
training-time `eval.csv` (no 1-2 number used): s0 550k (1,228.8), s1 650k (1,139.5), s2 1M
(1,201.2). For s2 that is the final point, so no extra checkpoint was evaluated. As in the
default-arm record, episodes 0–9 of the 1-1 re-eval are the selection episodes, so the best-on-1-1
**1-1** numbers are optimistically biased; their 1-2 numbers are not.

## Question
On one machine, with everything else fixed, does the shaped reward make DDQN go further on 1-1
(score = mean max_x over the last 3 eval points, 30 episodes) or finish it more often than the
default reward? Is the difference larger than DDQN's run-to-run noise? Do the shaped agents
transfer to 1-2 better?

## Results
Files (`analysis/`): `scores.csv` (one row per run), `curves.csv` (per eval point: each seed, seed
mean, min, max, which arm is ahead), `generalization.csv` (stage-4 table, both arms), `stats.json`
(everything below, incl. bootstrap CIs and cross-checks), `fig_stage3_gtx.png`, the script.
`stage4-shaped/`: `eval_levels.csv`, `metrics.csv`, `summary.json` copied unchanged from the
stage-4 run folder (same SHA-256).

Bootstrap: B = 10,000, percentile, fresh `np.random.default_rng(0)` per interval. With n = 3 there are
only 10 distinct resampled means, so the CIs are crude.

### 1. Main comparison, 1-1 (same machine)

| Seed | Shaped score | Default score | Shaped − default | Completions (last 3 points, of 30) shaped / default | First eval point with mean ≥ 1,000 shaped / default |
|---|---|---|---|---|---|
| 0 | 581.6 | 1,147.6 | −566.0 | 0 / 1 | 550k / 250k |
| 1 | 903.8 | 980.0 | −76.2 | 0 / 0 | 550k / 650k |
| 2 | 1,013.1 | 926.8 | +86.3 | 0 / 0 | 950k / 750k |
| **Mean ± std** | **832.8 ± 224.3** | **1,018.2 ± 115.2** | **−185.3** | 0 / 1 of 90 | — |
| 95% CI (seed bootstrap) | [581.6, 1,013.1] | [926.8, 1,147.6] | paired by seed **[−566.0, +86.3]**; unpaired [−436.5, +14.8] | | |

- Shaped is ahead on 1 of 3 seeds. Every score matches `summary.json` `eval.final` (581.63 / 903.77 /
  1,013.1 / 1,147.63 / 980.0 / 926.83).
- Other final-window measures, shaped vs default (per seed s0 / s1 / s2): median max_x 485.0 / 848.0 /
  1,015.5 vs 1,127.5 / 816.5 / 898.0; share of episodes past x = 1,000: 0.133 / 0.433 / 0.500 vs 0.633 /
  0.467 / 0.433; `default_return` (the common scale) 511.5 / 817.2 / 920.4 vs 1,059.1 / 893.9 / 839.9.
- **Curves** (`fig_stage3_gtx.png`, `curves.csv`): the shaped seed mean is ahead at **5 of 21** eval
  points (150k, 400k, 500k, 550k, 600k). Mean of the seed-mean curve over 10k–1M (trapezoid): shaped
  730.3, default 813.6. The seed-mean curve first reaches ≥ 1,000 at 550k (shaped, 1,020.5, the only
  such point) and 650k (default).
- **Shaped s0 is the outlier:** its best point is 1,228.8 at 550k, but its last three points are 489.0 /
  837.8 / 418.1. Without s0 the two arms overlap (s1, s2: −76.2, +86.3).
- **Flags.** Training (`summary.json` `totals.flag_gets`, same count in `metrics.csv`): shaped 2 / 1 / 1
  (first at 812,248 / 965,160 / 725,702), default 2 / 2 / 0 (first at 810,156 / 909,848 / none): 4 vs 4.
  Evaluation, all 21 points × 10 episodes: shaped 0 of 630, default 1 of 630 (s0, at 950k).
- **Training episodes** (behaviour policy, last 100 episodes): max_x shaped 1,109.2 / 927.4 / 1,023.1,
  default 949.3 / 1,031.0 / 1,038.1; `default_return` shaped 1,018.4 / 841.3 / 932.3, default 861.1 /
  938.2 / 951.4. So in training the arms are level; the gap is in the greedy evaluation, mostly s0.

### 2. Is it beyond run-to-run noise? (node DDQN proposal runs)
Alon found (comms, 2026-11-23 04:20 and 11:40) that on the RX 7900 XTX a same-seed DDQN rerun before
the MIOpen fix ends with a different result. Correction (Alon, comms 2026-11-24T1110): these are not
independent samples but reruns that share a seed and their early training (initial weights and the
first 88k–549k steps); over the 13 runs he sees no seed effect (intraclass correlation ≈ 0,
within-seed SD 198), which 3 seeds cannot rule out. **Recomputed from his files:** 12 distinct proposal-DDQN runs with
`eval.csv` (`stage2_ddqn_s0–2`, `det1m_ddqn_s{0,1,2}_{a,b}`, `fast1m_ddqn_s{0,1,2}_a`; the `_b`
fast runs have a byte-identical `eval.csv`, checked) give 1,021.9 ± 203.5; adding the 13th,
`p5full_ddqn_s1_fc` = 917.4 (cited from `2026-11-22_pr5-pr7-checks/p5_compare_full.txt`, its
`eval.csv` is not in the repo), gives **1,013.8 ± 197.0, range 693.9–1,324.4: Alon's 1,014 ± 197
(694–1,324) reproduced.** (`p5full_ddqn_s2_fc_tt1`, 1,324.4, is bit-identical to `det1m_ddqn_s2_b`
and not counted twice.)

| Yardstick (σ = 197.0, one run) | Value |
|---|---|
| SD of a 3-seed mean, σ/√3 | 113.7 |
| SD of a difference of two 3-seed means, σ·√(2/3) | 160.8 |
| Observed shaped − default | −185.3 = **−1.15 of that SD** |
| GTX default scores inside the node range 694–1,324 | 3 of 3 |
| GTX shaped scores inside it | 2 of 3 (s0, 581.6, is below it) |
| SD of the 6 GTX runs pooled | 189.1 |

**Verdict:** the difference is **not beyond run-to-run noise.** A shaped − default gap of this size
appears by chance between two 3-run groups with the same settings (it is about 1.2 SD of such a
difference); the paired CI covers 0; shaped wins 1 of 3 seeds. The direction is, if anything,
against the shaped reward, and it rests on one seed (s0). Caveat: σ comes from the node
(`--fast-layers` on, another GPU and commit), used here only as a size of noise; the GTX 1080's own
pooled spread (189.1) is similar.

**Second comparison (cross-machine, Alon's caveat applies):** GTX shaped vs node main
`stage2_ddqn_s0–2` (1,191.8 / 1,077.2 / 1,258.7 = 1,175.9 ± 91.8): −343.1, unpaired CI
[−572.0, −138.7]. This looks clear but is not a reward effect: the node main runs sit at the top of
the 13-run distribution (mean 1,013.8), run with `--fast-layers` on another GPU, and their seeds do not
pair with the GTX seeds. Against the 13-run mean the shaped arm is −181.0, the same size as the
same-machine gap.

### 3. Reward hacking and reward components
Run flags (`summary.json` `hacking.run_flags`): **none** in all 6 runs. Episode flags over all
training episodes (shaped s0 / s1 / s2 vs default s0 / s1 / s2; thresholds = `HackingThresholds`
defaults, not re-tuned):

| Flag | Shaped | Default |
|---|---|---|
| `stall` | 43 / 40 / 48 | 36 / 37 / 72 |
| `death_after_stall` | 20 / 24 / 36 | 16 / 24 / 23 |
| `clock_out` | 3 / 3 / 8 | 6 / 8 / 2 |
| `jump_spam` | 0 / 1 / 1 | 1 / 1 / 1 |
| `score_farming`, `unexplained_reward`, `stall_high_return` | 0 | 0 |
| training episodes | 6,678 / 6,978 / 6,365 | 7,318 / 6,467 / 6,335 |

`return_rise` (last vs first 100 training episodes) shaped 0.63 / 0.33 / 0.49 with `max_x_change`
0.44 / 0.22 / 0.36, so "return up, x flat" did not fire. `death_after_stall` (the shaped-specific
suicide risk) is 80 of 20,021 vs 63 of 20,120 training episodes (0.4% vs 0.3%). In the final eval window
no episode was flagged (`flagged_episodes` 0 in all 6 runs).

Shaped reward components, mean per training episode (`metrics.csv`; all episodes / first 100 / last 100):

| Run | progress | completion | death | stall | time | shaped return | default return |
|---|---|---|---|---|---|---|---|
| s0 | 753.2 / 732.0 / 1,069.2 | 0.15 / 0 / 0 | −99.96 / −100 / −99.0 | −3.53 / −31.36 / −1.11 | −5.98 / −10.26 / −7.59 | 643.9 / 590.4 / 961.5 | 709.8 / 669.4 / 1,018.4 |
| s1 | 713.5 / 717.6 / 887.3 | 0.07 / 0 / 0 | −99.97 / −100 / −99.0 | −3.04 / −22.92 / −3.35 | −5.72 / −9.05 / −6.62 | 604.8 / 585.6 / 778.4 | 671.3 / 660.1 / 841.3 |
| s2 | 763.7 / 713.7 / 983.1 | 0.08 / 0 / 0 | −99.97 / −100 / −99.0 | −4.65 / −18.41 / −2.46 | −6.28 / −8.47 / −7.55 | 652.9 / 586.8 / 874.1 | 718.8 / 659.5 / 932.3 |

- The terms add up to `shaped_return` exactly in every episode (max |difference| 0.0).
- No episode has `shaped_progress` > max_x − 40 + 5, so progress was not farmed by going back and forth.
- **How the shaping acted in practice:** almost every episode ends in death (−100 in ≥ 99% of them).
  The +500 completion bonus was paid in 4 training episodes out of 20,021. The stall term fell from
  −18 to −31 per episode (first 100 episodes) to −1 to −3 (last 100). So, apart from a −100 at the death step that
  almost every episode gets, the shaped signal was mostly the dense progress term, much like the
  default reward. This may be why the arms barely differ. It is an interpretation, not a measured effect.

### 4. Generalization (stage 4), zero-shot on 1-2
30 episodes per checkpoint and level, eval seed 1000, ε 0.05, mixed starts. Default rows are the
stage-4 GTX record `public/experiments/stage-4-generalization/2026-11-21_main-prelim/`.

| Checkpoint | 1-1 | 1-2 | 1-2 median | Ratio 1-2/1-1 | 1-2 − random | Runs into the 2,000-step cap on 1-2 |
|---|---|---|---|---|---|---|
| shaped s0 final | 561.9 | 515.7 | 418.5 | 0.92 | −132.5 | 4 |
| shaped s1 final | 928.0 | 643.1 | 666.0 | 0.69 | −5.1 | 2 |
| shaped s2 final (= best on 1-1) | 991.8 | 327.6 | 252.0 | 0.33 | −320.6 | 8 |
| **shaped finals, mean ± std** | **827.2 ± 232.0** | **495.5 ± 158.7** | | 0.65 | −152.7 | |
| default finals, mean ± std | 996.3 ± 22.4 | 448.0 ± 32.5 | | 0.45 | −200.2 | 1 / 0 / 9 |
| shaped s0 best-on-1-1 (550k) *(1-1 biased)* | 1,134.1 | 370.9 | 331.5 | 0.33 | −277.3 | 9 |
| shaped s1 best-on-1-1 (650k) *(1-1 biased)* | 1,106.2 | 314.8 | 179.0 | 0.28 | −333.4 | 0 |
| default best-on-1-1 (950k / 650k / 800k), mean | 1,171.7 | 504.5 | | 0.45 | −143.7 | 0 / 0 / 14 |
| random (2 actions) | 844.6 | **648.2** | | 0.77 | 0 | |

- **No checkpoint reaches either flag** in the 1-2 evaluation, and none on 1-1 here (default s0
  best-on-1-1 had 1 of 30 on 1-1).
- **Final checkpoints on 1-2, shaped − default:** +47.5, per seed +86.4 / +157.6 / −101.5, paired CI
  [−101.5, +157.6]: no detectable difference with 3 seeds. **Every final checkpoint of both arms stays below random play
  on 1-2** (shaped s1 is the closest, −5.1). Episode-paired against random (same eval seed): shaped
  finals beat random in 24 of 90 episodes, default finals in 23 of 90.
- The shaped finals' higher ratio (0.65 vs 0.45) comes mostly from their **lower 1-1 score** (s0:
  561.9), not from more progress on 1-2.
- Checks: the random reference is episode-for-episode identical to the default-arm record (844.6 / 648.2).
  Re-eval episodes 0–9 on 1-1 of each shaped final are identical (max_x, length) to its 10
  training-time eval episodes at 1M. **CPU vs CUDA:** the default record was evaluated on the CPU; the
  default s0 final re-evaluated here on CUDA gives the same 60 episodes (970.53 / 429.27), so the two
  records compare directly.

## Notes
1. **Headline:** on the GTX 1080, shaped DDQN 832.8 ± 224.3 vs default 1,018.2 ± 115.2 on 1-1
   (−185.3, paired CI [−566.0, +86.3]). That is within DDQN's run-to-run noise (13 node runs: σ 197.0).
   Completions 0 vs 1 of 90 in the final window, 4 vs 4 training flags. On 1-2: 495.5 vs 448.0, both below
   random (648.2). **No evidence that the shaped reward helps**, in progress, completion or transfer.
   With 3 seeds per arm, an effect smaller than about 1.5–2 × 160.8 ≈ 240–320 px would not be detectable.
2. Shaped s0 falls from 1,228.8 at 550k to 418.1 at 1M. Its training last-100 max_x is the highest
   of all six runs (1,109.2), so the fall is in the greedy policy, not in the behaviour. Worth a video
   before the report calls it a reward effect.
3. The default arm is reused from stage 2 (Protocol step 2; code path bit-identical when checked on 2026-11-20). The two arms
   ran on different days, with a different number of processes side by side and different commits
   (`0a9ef5d` vs `74af216`; `git diff --stat` on `public/project/src`: `baseline_ddqn/agent.py`,
   `baseline_ddqn/train.py`, `mario_common/snapshot.py` and others changed, for the snapshots / resume
   and PR #5). **Checked 2026-11-23:** `ddqn_default_1-1_s0`'s exact command was rerun on `74af216`
   and on `0a9ef5d` (GTX 1080, ~4–5 min each), and `metrics.csv` was compared with the original run
   (time column excluded). Both reruns match it row for row through episode 32 (step 10,191, just
   after learning starts at 10k). From there **both** differ from it, the `0a9ef5d` rerun included,
   which is the original code: at episode 32 `mean_q` differs in the 6th digit, and the episodes
   split after that. So the split is CUDA run-to-run nondeterminism (the main runs don't use
   `--deterministic`), not the code change. Like Alon's pre-#11 node runs, the main GTX runs are
   reruns that share a seed and their early training (to step ~10.2k), not exact replays. Outputs:
   `runs\checks\repro-{74af216,0a9ef5d}-default-s0\` (local). Speeds and wall times are not comparable
   in any case.
4. The default s2 run had no training flag, and shaped s2 the latest eval ≥ 1,000 (950k). Seed order is
   not stable between arms (default: s0 > s1 > s2; shaped: s2 > s1 > s0), as expected if the seed
   mostly picks a sample.
5. Not done here: videos (Protocol: "a few evaluation episodes per seed") and re-tuning the hacking
   thresholds (decision 7). The tuning screen (Protocol step 7) is separate.
6. Absolute local paths appear in `stage4-shaped/summary.json` (checkpoint paths), as in the other records.
