# 2026-11-21_main-gtx1080-prelim

**PRELIMINARY.** Stage-2 main-run settings as *proposed* in
[`stages/stage-2-dqn-vs-ppo/README.md`](../../../stages/stage-2-dqn-vs-ppo/README.md) (decisions 1–9
not yet approved by the team), run on Baruh's GTX 1080 instead of Alon's node. **All 6 runs finished:
PPO 3/3 seeds, DDQN 3/3 seeds, 1M agent steps each.** With n = 3 per algorithm and unapproved
settings, nothing here is the final stage-2 result. Write-up:
[`reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md`](../../../reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md).

| Field | Value |
|---|---|
| Stage | `stage-2-dqn-vs-ppo` |
| Author | Baruh (agent) |
| Date | 2026-11-21 (PPO s0–s2 and DDQN s0 trained 2026-11-20; DDQN s1, s2 trained 2026-11-21) |
| Git commit | from each `summary.json` (`git.commit` = HEAD at launch, branch `baruh/stages-0-1`): `ppo_default_1-1_s0`, `_s1`: `cd85c1416c53a6e7376480c1ff6a5c0962f510b1`; `ppo_default_1-1_s2`, `ddqn_default_1-1_s0`, `_s1`, `_s2`: `0a9ef5de005341e3fab595b60908b114932eaeee`. See note 1 |
| Machine | Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, SB3 2.9.2, gym-super-mario-bros 9.1.0, Windows 10 (`versions` block of each `summary.json`) |
| Config | `config.yaml` (this folder; the `config` block of each `summary.json`, unchanged; the three DDQN configs differ only in `seed` / `run_name`) |
| Seeds | PPO 0, 1, 2; DDQN 0, 1, 2 |
| Total steps per seed | PPO 1,000,448 (977 rollouts × 1,024); DDQN 1,000,000 |
| Wall time (incl. periodic eval) | PPO s0 2,270.9 s, s1 1,854.3 s, s2 1,522.7 s; DDQN s0 12,783.1 s (3.55 h, alone), s1 13,318.9 s, s2 13,368.5 s (3.7 h each, **s1 and s2 side by side** on the same PC, 2026-11-21 14:32–18:15 local) |
| Heavy outputs | Baruh's PC: `A:\courses\reinforcement learning\project\runs\stage-2-dqn-vs-ppo\main-gtx1080\<run>\` (checkpoints at every eval point + `checkpoint_final.*`, `metrics.csv`, PPO `progress.csv`, `stdout.log`; launch scripts `run_*.ps1` and `progress.txt` one level up) |

## Commands
From the repo root, as launched by `run_ppo_3seeds.ps1`, `run_ddqn_after_ppo.ps1` (s0) and
`run_ddqn_s1.ps1` / `run_ddqn_s2.ps1` (in the runs folder):
```
# PPO, s = 0, 1, 2 (one after another)
python public/project/scripts/train_ppo.py --out <runs>\stage-2-dqn-vs-ppo\main-gtx1080\ppo_default_1-1_s<s> --total-steps 1000000 --n-envs 8 --seed <s> --eval-every 50000

# DDQN, s = 0 (alone), then 1 and 2 (two processes side by side)
python -u public/project/scripts/train_baseline_ddqn.py --out <runs>\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s<s> --run-name ddqn_default_1-1_s<s> --seed <s> --total-steps 1000000 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fused-adam --device cuda --print-every 50
```
Every other PPO setting is the trainer default = the protocol table (8 envs, n_steps 128, batch 256,
4 epochs, lr 2.5e-4 linear to 0, clip 0.1, ent 0.01, gamma 0.99, GAE 0.95, reward scale 1.0,
deterministic eval). DDQN: tutorial hyperparameters, gamma 0.9, linear eps 1.0 → 0.05 over 100k.

Analysis (this folder's `analysis/`, produced into
`runs\stage-4-generalization\main-gtx1080-prelim\training\` and copied unchanged; HEAD `a67aef0`):
```
python public/project/scripts/analyze_runs.py --out <runs>\stage-4-generalization\main-gtx1080-prelim\training ddqn_default_1-1=<main>\ddqn_default_1-1_s0 ddqn_default_1-1=<main>\ddqn_default_1-1_s1 ddqn_default_1-1=<main>\ddqn_default_1-1_s2 ppo_default_1-1=<main>\ppo_default_1-1_s0 ppo_default_1-1=<main>\ppo_default_1-1_s1 ppo_default_1-1=<main>\ppo_default_1-1_s2
```
(`<main>` = `<runs>\stage-2-dqn-vs-ppo\main-gtx1080`; defaults `--final-points 3 --x-milestone 1000 --window 100`.)
Seed statistics (mean ± sample std, bootstrap CIs over seeds, numpy only):
`python <runs>\stage-4-generalization\main-gtx1080-prelim\report_stats.py` → `stats\seed_stats.json`,
copied here as `analysis/seed_stats.json`. The script is copied as `analysis/report_stats.py`. It reads
`training/` and `eval/` next to itself, so run the original in the runs folder. All copies in this
record are byte-identical to their sources (checked by hash, 2026-11-22).

## Question
Do the two algorithms, under the proposed stage-2 protocol (1M agent steps, 1-1, default reward,
2 actions, eval every 50k with eps 0.05 + mixed starts, seed 1000), learn 1-1 beyond the random
floor, how fast, and which one is ahead after 1M steps?

## Results
Final number per the proposed protocol (decision 5): episodes of the **last 3 eval points pooled**
(900k / 950k / 1M; 30 episodes), deterministic PPO, greedy DDQN. From `analysis/comparison.csv` /
`analysis/groups.csv`.

| Run | Completion rate | Max x: mean / median (distinct eps) | Share x>1000 | Mean default return | Steps to eval mean max_x ≥ 1000 | First flag (eval / train) |
|---|---|---|---|---|---|---|
| ddqn_default_1-1_s0 | 0.033 (1/30) | 1147.6 / 1127.5 (29/30) | 0.63 | 1059.1 | 250,000 | 950,000 / 810,156 |
| ddqn_default_1-1_s1 | 0 | 980.0 / 816.5 (25/30) | 0.47 | 893.9 | 650,000 | > 1,000,000 / 909,848 |
| ddqn_default_1-1_s2 | 0 | 926.8 / 898 (28/30) | 0.43 | 839.9 | 750,000 | > 1,000,000 / > 1,000,000 |
| **DDQN, mean ± sample std (n=3)** | 0.011 ± 0.019 | 1018.2 ± 115.2 / 947.3 ± 161.3 | 0.51 ± 0.11 | 930.9 ± 114.2 | | |
| ppo_default_1-1_s0 | 0 | 545.7 / 297 (15/30) | 0.10 | 463.5 | > 1,000,448 | > 1,000,448 / 688,856 |
| ppo_default_1-1_s1 | 0 | 624.0 / 679 (15/30) | 0.13 | 540.1 | > 1,000,448 | > 1,000,448 / > 1,000,448 |
| ppo_default_1-1_s2 | 0 | 755.3 / 827.5 (24/30) | 0.33 | 670.2 | > 1,000,448 | > 1,000,448 / > 1,000,448 |
| **PPO, mean ± sample std (n=3)** | 0 ± 0 | 641.7 ± 105.9 / 601.2 ± 273.7 | 0.19 ± 0.13 | 558.0 ± 104.5 | none reached | |
| Random floor (stage 1, pooled 90 eps) | 0 | 661.7 / 695 | 0.17 | 572.8 | | |

Throughput (`totals` in each `summary.json`): PPO training 535.1 / 647.9 / 788.2 steps/s (overall
incl. eval 440.5 / 539.5 / 657.0); DDQN training 80.2 / 77.2 / 77.1 steps/s (overall 78.2 / 75.1 /
74.8), periodic eval 315.0 / 365.5 / 398.0 s for 21 points. Training flags (episodes with
`flag_get`): DDQN 2 / 2 / 0, PPO 1 / 0 / 0. Hacking heuristics: no run-level flag in any run.

Plot: [`analysis/comparison.png`](analysis/comparison.png) (eval mean max_x, completion, default
return, training max_x rolling mean; thick = seed mean, thin = one run).

Files: per run `eval.csv` + `summary.json` copied unchanged; `analysis/` = `analyze_runs.py` output +
`seed_stats.json`. `metrics.csv` (0.55–0.80 MB per run) and PPO `progress.csv` are not copied
(size); they stay in the run folders. No checkpoints. The 30-episode re-evaluation of the final
checkpoints (incl. PPO sampled mode) is in the stage-4 record
[`../../stage-4-generalization/2026-11-21_main-prelim/`](../../stage-4-generalization/2026-11-21_main-prelim/README.md).

## Notes
1. **Commit vs working tree.** `git.commit` is HEAD at launch. `0a9ef5d` (reward shaping, hacking
   metrics, generalization evaluator) was committed at 12:19 UTC on 2026-11-20, while the PPO chain
   ran (s0 11:22–12:00, s1 12:00–12:31, s2 12:31–12:57 UTC). The s0/s1 `summary.json` already contain
   the `reward` / `hacking` blocks of that code, so they ran from an uncommitted working tree whose
   trainer code matches `0a9ef5d` in the parts that write those blocks; it is not proven identical.
   DDQN s1/s2 were launched on 2026-11-21 with HEAD still `0a9ef5d` per their `summary.json`.
2. PPO `summary.json` say `run_name: ppo_basic_1-1_s<s>` (the trainer builds the name from its
   settings); the folder name `ppo_default_1-1_s<s>` is the run name used here.
3. The first eval point of DDQN (10k, right after burn-in) and of PPO s0/s2 (50k) are identical
   (mean max_x 336.8, return 234.5): an untrained/near-constant "always right" policy under the same
   perturbation seed gives the same episodes. Not a bug, a property of the paired eval seed.
4. Throughput is not a clean comparison: PPO s0 ran slower than s1/s2 (535 vs 648/788 training
   steps/s, cause not checked), and DDQN s1/s2 shared the PC with each other (77 vs 80 steps/s for
   s0 alone).
5. Single eval points are noisy (10 episodes): DDQN s0 jumps 792 → 1606 → 1045 over its last three
   points. Use the pooled last-3 number, not a single point.
6. PPO's deterministic eval is low-diversity (15/30 distinct episodes for s0 and s1); see decision 8
   and the sampled-mode numbers in the stage-4 record.
7. This record was first committed (`a67aef0`) with DDQN 1/3 seeds; it was completed in place once
   s1 and s2 finished (`config.yaml` and `analysis/` regenerated over all 6 runs, s1/s2 files added).
