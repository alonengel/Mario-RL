# 2026-11-26_tuning-gtx1080

Stage-3 **limited tuning** (decision 5): learning rate × batch size. **DDQN**: the full 3 × 2 grid
on the GTX 1080, 3 seeds per config (10, 11, 12; 18 runs × 1M steps). **PPO**: the 3 × 2 screen on
Alon's node, seed 10 only (6 runs, from the stage-6 node delivery); its planned seeds 11–12
confirmation (best + anchor) was queued on the node but not run for this record. Default reward on both (shaping gave
no detectable gain in stage 3). DDQN runs: Baruh's PC (queue); PPO runs: Alon (node); record and
analysis: Baruh (agent).

| Field | Value |
|---|---|
| Stage | `stage-3-reward-shaping` |
| Author | DDQN runs: Baruh (GTX 1080, resumable queue); PPO runs: Alon (node); record and analysis: Baruh (agent) |
| Date | DDQN seed 10: 2026-11-23 17:29 – 2026-11-26 12:28 UTC (paused and resumed, see below); seeds 11–12: 2026-11-26 09:38 – 20:54 UTC (`summary.json` `started_at` / `finished_at`). PPO screen: node, 2026-11-26 (Alon's message) |
| Git commit | DDQN seed 10: `200f1a6` (`main` before #8, original replay buffer). DDQN seeds 11–12: `d52a6a8` (`main` after #8, #13–#16, compact replay buffer). PPO screen: `2ffdcb3` (`main` after #8; log header `git=`). Analysis: branch `baruh/tuning-novelty-results` from `main` `d52a6a8` |
| Machine | DDQN: Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, numpy 2.5.4, gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1, Windows 10 (`versions` identical in all 18 `summary.json`). PPO: Alon's node, AMD RX 7900 XTX, ROCm/HIP 7.16.26385 (log header) |
| Config, DDQN | the stage-2/3 DDQN setting except lr and batch: 2 actions, γ 0.9, buffer 100k, burn-in 10k, learn every 3 steps, target sync 10k, ε linear 1.0 → 0.05 over the first 100k steps, `--fused-adam`, default reward (9.1.0, clipped ±15 per frame), 1M steps; eval at 10k and every 50k (21 points), 10 episodes, seed 1000, ε 0.05, mixed starts ≤ 30, cap 2,000 steps. **Default config = lr 2.5e-4 / batch 32** (the stage-2/3 main DDQN). Checked key by key in `summary.json` `config`: the 18 runs differ only in `lr`, `batch_size`, `seed`, `run_name`, plus six keys that the `d52a6a8` code logs and `200f1a6` did not (`run.aug`, `aug_pad`, `train_start_mode`, `train_random_start_max`, `train_sticky`, `train_perturbation.evaluation`), all at their "off" values |
| Config, PPO | the stage-3 PPO setting (job files `2026-11-24T2000_ppo-lr*_rs15_1-1_s10.md`, commit `ad3be7a`): SB3 PPO, 8 envs × 128 steps, 4 epochs, lr linear to 0, clip 0.1, γ 0.99, `--reward-scale 0.06666666666666667`, `--fast-layers`, `--fused-adam`, default reward, 1M steps (1,000,448), eval every 50k (20 points), same eval protocol. **Anchor = lr 2.5e-4 / minibatch 256** (the stage-2/3 PPO). Minibatch 128 = 8 minibatches per epoch instead of 4, so twice the gradient steps per rollout |
| Seeds | DDQN 10, 11, 12 per config (tuning seeds, never the main seeds 0–2); PPO 10 |
| Total steps per run | DDQN 1,000,000 (`totals.steps`); PPO 1,000,448 (977 rollouts) |
| Wall time | DDQN seed 10: 11,344–13,745 s (74.8–92.0 train steps/s; 3 runs side by side plus pauses); seeds 11–12: 9,137–11,690 s (87.3–113.2). PPO: minibatch 128 1,588–1,647 s (≈ 690–704 train steps/s), minibatch 256 1,210–1,229 s (≈ 916–923). Different load and commits, so speeds are not a config effect for DDQN |
| Heavy outputs | DDQN: `A:\courses\reinforcement learning\project\runs\stage-3-reward-shaping\tuning-gtx1080\<run>\` (checkpoint at every eval point + final, `metrics.csv`, `eval.csv`, `summary.json`). PPO: Alon's node; logs in `public/experiments/stage-6-novelty/2026-11-26_node/logs/` |

## Replay buffer: seed 10 vs seeds 11–12
Seed 10 ran on `200f1a6` with the original `ReplayBuffer` (5 frames per transition); seeds 11–12 on
`d52a6a8` with PR #8's `CompactReplayBuffer` (each frame stored once). PR #8 documents the compact
buffer as a drop-in with the same constructor, `add()`, `sample()` and the same single rng call per
batch, so it **draws the same batches, byte for byte** (`public/project/src/baseline_ddqn/compact_replay.py`
docstring; checked by `compact_replay_check.py` on synthetic streams and real 1-1 frames; commit
`ac7e618`: "30k-step DDQN on main vs this branch bit-identical" on the node). So the buffer is
**behaviour-identical by design and by test**; it changes memory (about 0.7 GB instead of 3.5 GB at
100k transitions), not learning. The other code between the two commits (#13 videos, #15 novelty
flags off by default, docs) does not touch the DDQN update. GPU training is not bit-reproducible
anyway (CUDA nondeterminism, stage-3 main record note 3).

All six seed-10 runs were **paused and resumed** from their 100k-step snapshots (PR #7) once or twice
(`summary.json` `snapshots.resumes`; log lines after the snapshot were dropped and re-run). Seeds
11–12 ran without a resume. Seed 10 is therefore confounded with commit and resume; see note 3.

## Commands
DDQN, through the resumable queue (`queue-stage3-tuning\` for seed 10, `queue-stage3-tuning-seeds\`
for 11–12, job files `ddqn-lr<lr>-b<b>_default_1-1_s<s>.md`), from the repo root:
```
python -u public/project/scripts/train_baseline_ddqn.py --out {out} --run-name ddqn-lr<lr>-b<b>_default_1-1_s<s> \
  --seed <s> --total-steps 1000000 --reward default --lr <lr> --batch-size <b> \
  --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 \
  --eval-seed 1000 --save-at-eval --save-every 0 --snapshot-every 100000 --fused-adam --device cuda --print-every 50
```
PPO (job files above; `{out}` mapped by the node):
```
python -u public/project/scripts/train_ppo.py --out {out} --run-name ppo-lr<lr>-b<mb>_rs15_1-1_s10 --seed 10 \
  --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 \
  --fast-layers --fused-adam --device cuda --reward-scale 0.06666666666666667 --lr <lr> --batch-size <mb>
```
Analysis (numpy + matplotlib, from the repo root):
```
python public/experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/analysis/tuning_stats.py
```

## Question
Within lr {1e-4, 2.5e-4, 5e-4} × batch {32, 64} (DDQN) or minibatch {128, 256} (PPO), does any
config score clearly higher on 1-1 than the default, enough to change the configuration carried
forward? Tuning is on 1-1 only and never on the main seeds or on 1-2.

## Files
- `gtx1080/ddqn-lr{0.0001,0.00025,0.0005}-b{32,64}_default_1-1_s{10,11,12}/`: `eval.csv` (one row per
  eval episode) and `summary.json`, copied unchanged from the heavy-output folder. `metrics.csv` (the
  per-episode training log) is not copied; it stays in the heavy-output folder. (The folder is called
  `gtx1080/`, not `runs/`, which `.gitignore` excludes.)
- PPO inputs, read in place: `public/experiments/stage-6-novelty/2026-11-26_node/logs/ppo-lr*_rs15_1-1_s10.log`
  (console logs only; no `eval.csv` or `progress.csv` for the screen in the repo).
- `analysis/`: `tuning_stats.py`, `stats.json` (everything below, incl. CIs, curves and checks),
  `scores.csv` (one row per run), `fig_tuning.png`.

Score of a run = mean max_x over the 30 episodes of its last 3 eval points (DDQN 900k / 950k / 1M;
PPO 900,096 / 950,272 / 1,000,448). For PPO it is the mean of the three per-point `max_x mean`
values in the `[eval]` log lines (each the exact mean of 10 integers, printed to 0.1, so no rounding
loss). Bootstrap: B = 10,000, percentile, a fresh `np.random.default_rng(0)` per interval. Differences
vs the default: "paired" resamples the 3 per-seed differences, "unpaired" resamples both groups.
With n = 3 there are only 10 distinct resampled means, so the CIs are crude.

## Results

### 1. DDQN grid (GTX 1080, default reward, 3 seeds per config)
| lr / batch | s10 | s11 | s12 | Mean ± std | 95% CI | − default | paired CI | unpaired CI |
|---|---|---|---|---|---|---|---|---|
| 1e-4 / 32 | 743.4 | 782.4 | 1,014.9 | 846.9 ± 146.8 | [743.4, 1,014.9] | −85.6 | [−184.4, −20.2] | [−264.3, +93.1] |
| 1e-4 / 64 | 949.1 | 1,089.1 | 1,080.1 | 1,039.4 ± 78.4 | [949.1, 1,089.1] | +106.9 | [+12.9, +286.5] | [−28.0, +241.8] |
| **2.5e-4 / 32 (default)** | 927.8 | 802.6 | 1,067.2 | **932.5 ± 132.3** | [802.6, 1,067.2] | | | |
| 2.5e-4 / 64 | 896.1 | 1,119.2 | 824.7 | 946.7 ± 153.6 | [824.7, 1,119.2] | +14.1 | [−242.4, +316.6] | [−172.2, +200.5] |
| 5e-4 / 32 | 867.6 | 911.7 | 832.1 | 870.5 ± 39.9 | [832.1, 911.7] | −62.0 | [−235.1, +109.1] | [−188.6, +67.4] |
| 5e-4 / 64 | 490.7 | 900.1 | 1,045.5 | 812.1 ± 287.7 | [490.7, 1,045.5] | −120.4 | [−437.1, +97.5] | [−437.1, +152.7] |

- **Flat within the noise.** The six config means span 812.1–1,039.4. The pooled within-config SD
  is 159.8 (SD over all 18 runs 154.8), so the SD of a difference of two 3-run means is 130.4; the
  largest gap to the default (+106.9, lr 1e-4 / 64) is 0.82 of it. Every **unpaired** CI covers 0.
- **Two paired CIs exclude 0, in opposite directions at the same lr:** 1e-4 / 64 above the default
  on all 3 seeds (+21.3 / +286.5 / +12.9), 1e-4 / 32 below on all 3 (−184.4 / −20.2 / −52.3). With 3
  seeds a paired percentile CI excludes 0 whenever the 3 differences share a sign (chance 1/4 per
  comparison under no effect), and there are 5 comparisons, so this is not evidence of an effect.
  The pairing is also weak: a shared seed fixes the initial weights and env seeds, but GPU training
  diverges, and seed 10 differs in commit and resume (note 3).
- **Marginals:** lr 1e-4 / 2.5e-4 / 5e-4: 943.2 / 939.6 / 841.3; batch 32 / 64: 883.3 / 932.7.
  The lr 5e-4 mean is pulled down by one run (5e-4 / 64 s10, 490.7, the lowest of the 18).
- **Same config, other seeds:** the default config scored 1,018.2 ± 115.2 on the main seeds 0–2
  (stage-3 DDQN default arm, `0a9ef5d`) and 932.5 ± 132.3 here on seeds 10–12: a −85.7 shift from
  the seeds alone, the same size as most gaps in the table.
- **Completions:** 0 of 30 in the final window in all 18 runs (0 of 540). Over all 21 eval points,
  one eval episode in 18 × 210 reached the flag (5e-4 / 32 s12). Training flags (`totals.flag_gets`):
  31 in total, 0–4 per run (per config in `stats.json`).
- **Random play** on 1-1 (mixed-start eval reference) scores 844.6: 6 of 18 runs are below it; of the
  config means, 5e-4 / 64 (812.1) is below it and 1e-4 / 32 (846.9) level with it.
- `run_flags` (hacking) empty in all 18 runs. Every score equals `summary.json`
  `eval.final.aggregate.max_x_mean`; every run has 21 complete eval points of 10 episodes.

### 2. PPO screen (node, reward × 1/15, seed 10 only)
| lr | Minibatch 128 | Minibatch 256 | 128 − 256 |
|---|---|---|---|
| 1e-4 | 671.1 | 570.4 | +100.7 |
| 2.5e-4 | 928.5 | 664.0 (anchor) | +264.5 |
| 5e-4 | **1,266.7** | 595.1 | +671.6 |

- **All six scores match Alon's message** (`alon-results-message.md` section 1) to 0.1.
- **Suggestive, 1 seed:** minibatch 128 is ahead at every lr, and lr 5e-4 / 128 is the highest
  (+602.7 over the anchor). For one seed per cell the relevant noise is the run-to-run SD of PPO at
  1/15, about 200 (pooled within-arm SD 202.3 in the stage-3 PPO record, seeds 0–2), so the SD of a
  difference of two single runs is about 286: +602.7 is about 2.1 of it. The three 128-vs-256 gaps
  share seed 10 and neighbouring settings, so they are not three independent confirmations.
- **No completions** in the last 3 evals of any PPO run (`completion 0.00` on all 18 lines); the
  best single eval episode of 5e-4 / 128 there reached x = 2,472 (flag x ≈ 3,161).
- **Training flags:** at the last progress line of each log (step 993,280) 4 / 9 / 57 (minibatch 128,
  lr 1e-4 / 2.5e-4 / 5e-4) and 5 / 9 / 4 (minibatch 256). Alon reports 59 for 5e-4 / 128 over the
  whole run; the log ends its progress lines 7,168 steps before the end, so the two are consistent.
- **Not checked here:** entropy and KL (Alon: no update with entropy below 0.05). `progress.csv` of
  the screen is not in the repo.
- The anchor on seed 10 (664.0) is within the anchor's seed spread on seeds 0–2 (636.3 / 1,028.7 /
  714.6, stage-3 PPO default arm).

## Notes
1. **Verdict, DDQN:** no config is detectably better than the default with 3 seeds; the grid is flat
   in this range. **The default (lr 2.5e-4 / batch 32) is kept.** No tuned DDQN config enters
   stage 4.
2. **Verdict, PPO:** the screen points at lr 5e-4 / minibatch 128, but on one seed. It is a candidate,
   not a result: the stage-3 plan's confirmation step (seeds 11–12 of the best and the anchor) was
   not run, so the screen is unconfirmed and the anchor stays the PPO setting.
3. **Seed 10 is confounded (DDQN).** Its six runs ran on `200f1a6` with the original buffer and were
   resumed from snapshots; seeds 11–12 ran on `d52a6a8` without a resume. The seed-10 mean over the
   six configs is 812.4, vs 934.2 (s11) and 977.4 (s12), −143.4 vs the other two. This difference
   cannot be split into seed, commit and resume with these runs; the buffer itself is documented as
   batch-identical (above). The shift is not uniform: seed 10 minus the mean of seeds 11–12 ranges
   from −4.3 (5e-4 / 32) and −7.1 (default) to −482.1 (5e-4 / 64), and seed 10 is the lowest seed
   in only 3 of the 6 configs (1e-4 / 32, 1e-4 / 64, 5e-4 / 64; `stats.json` `ddqn_summary`).
4. The DDQN grid deviates from the stage-3 plan (1-seed screen, then best + default on 3 seeds): all
   six configs got 3 seeds, which avoids picking a config on one seed.
5. Tuning used 1-1 and seeds 10–12 only; nothing here was evaluated on 1-2.
