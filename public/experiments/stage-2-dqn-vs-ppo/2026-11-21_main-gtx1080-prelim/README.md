# 2026-11-21_main-gtx1080-prelim

**PRELIMINARY.** Stage-2 main-run settings as *proposed* in
[`stages/stage-2-dqn-vs-ppo/README.md`](../../../stages/stage-2-dqn-vs-ppo/README.md) (decisions 1–9
not yet approved by the team), run on Baruh's GTX 1080 instead of Alon's node. PPO has 3 of 3 seeds;
**DDQN has 1 of 3 seeds** (s1 and s2 were training when this record was written). Nothing here is a
DDQN-vs-PPO result yet.

| Field | Value |
|---|---|
| Stage | `stage-2-dqn-vs-ppo` |
| Author | Baruh (agent) |
| Date | 2026-11-21 (runs trained 2026-11-20) |
| Git commit | from each `summary.json` (`git.commit` = HEAD at launch, branch `baruh/stages-0-1`): `ppo_default_1-1_s0`, `_s1`: `cd85c1416c53a6e7376480c1ff6a5c0962f510b1`; `ppo_default_1-1_s2`, `ddqn_default_1-1_s0`: `0a9ef5de005341e3fab595b60908b114932eaeee`. See note 1 |
| Machine | Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, SB3 2.9.2, gym-super-mario-bros 9.1.0, Windows 10 (`versions` block of each `summary.json`) |
| Config | `config.yaml` (this folder; the `config` block of each `summary.json`, unchanged) |
| Seeds | PPO 0, 1, 2; DDQN 0 (1 and 2 still running) |
| Total steps per seed | PPO 1,000,448 (977 rollouts × 1,024); DDQN 1,000,000 |
| Wall time | PPO s0 2,270.9 s, s1 1,854.3 s, s2 1,522.7 s; DDQN s0 12,783.1 s (3.55 h). Including evaluation |
| Heavy outputs | Baruh's PC: `A:\courses\reinforcement learning\project\runs\stage-2-dqn-vs-ppo\main-gtx1080\<run>\` (checkpoints every 50k + `checkpoint_final.*`, `metrics.csv`, PPO `progress.csv`, `stdout.log`) |

## Commands
From the repo root, as launched by `run_ppo_3seeds.ps1` / `run_ddqn_after_ppo.ps1` (in the runs
folder; one after another, nothing else training):
```
# PPO, s = 0, 1, 2
python public/project/scripts/train_ppo.py --out <runs>\stage-2-dqn-vs-ppo\main-gtx1080\ppo_default_1-1_s<s> --total-steps 1000000 --n-envs 8 --seed <s> --eval-every 50000

# DDQN, seed 0
python -u public/project/scripts/train_baseline_ddqn.py --out <runs>\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s0 --run-name ddqn_default_1-1_s0 --seed 0 --total-steps 1000000 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fused-adam --device cuda --print-every 50
```
Every other PPO setting is the trainer default = the protocol table (8 envs, n_steps 128, batch 256,
4 epochs, lr 2.5e-4 linear to 0, clip 0.1, ent 0.01, gamma 0.99, GAE 0.95, reward scale 1.0,
deterministic eval). DDQN: tutorial hyperparameters, gamma 0.9, linear eps 1.0 → 0.05 over 100k.

Analysis (this folder's `analysis/`, produced into
`runs\stage-4-generalization\main-gtx1080-prelim\training\` and copied):
```
python public/project/scripts/analyze_runs.py --out <runs>\stage-4-generalization\main-gtx1080-prelim\training ddqn_default_1-1=<main>\ddqn_default_1-1_s0 ppo_default_1-1=<main>\ppo_default_1-1_s0 ppo_default_1-1=<main>\ppo_default_1-1_s1 ppo_default_1-1=<main>\ppo_default_1-1_s2
```

## Question
Do the two algorithms, under the proposed stage-2 protocol (1M agent steps, 1-1, default reward,
2 actions, eval every 50k with eps 0.05 + mixed starts, seed 1000), learn 1-1 beyond the random
floor, and how fast? (The comparison itself needs all 3 DDQN seeds.)

## Results
Final number per the proposed protocol (decision 5): episodes of the **last 3 eval points pooled**
(900k / 950k / 1M; 30 episodes), deterministic PPO, greedy DDQN. From `analysis/comparison.csv`.

| Run | Completion rate | Max x: mean / median (distinct eps) | Share x>1000 | Mean default return | Steps to eval mean max_x ≥ 1000 | First flag (eval / train) |
|---|---|---|---|---|---|---|
| ddqn_default_1-1_s0 | 0.033 (1/30) | 1147.6 / 1127.5 (29/30) | 0.63 | 1059.1 | 250,000 | 950,000 / 810,156 |
| ppo_default_1-1_s0 | 0 | 545.7 / 297 (15/30) | 0.10 | 463.5 | > 1,000,448 | > 1,000,448 / 688,856 |
| ppo_default_1-1_s1 | 0 | 624.0 / 679 (15/30) | 0.13 | 540.1 | > 1,000,448 | none / none |
| ppo_default_1-1_s2 | 0 | 755.3 / 827.5 (24/30) | 0.33 | 670.2 | > 1,000,448 | none / none |
| PPO, mean ± sample std (n=3) | 0 ± 0 | 641.7 ± 105.9 / 601.2 ± 273.7 | 0.19 ± 0.13 | 558.0 ± 104.5 | none reached | — |
| Random floor (stage 1, pooled 90 eps) | 0 | 661.7 / 695 | 0.17 | 572.8 | | |

Throughput (`totals` in `summary.json`): PPO training 535.1 / 647.9 / 788.2 steps/s (overall incl.
eval 440.5 / 539.5 / 657.0); DDQN 80.2 training steps/s, 78.2 overall, eval 315 s for 21 points.
Hacking heuristics: no run-level flag in any run.

Plot: [`analysis/comparison.png`](analysis/comparison.png) (eval mean max_x, completion, default
return, training max_x rolling mean; thin = one run).

Files: per run `eval.csv` + `summary.json` copied unchanged; `analysis/` = `analyze_runs.py` output.
`metrics.csv` (0.55–0.80 MB per run) and PPO `progress.csv` are not copied (size); they stay in the
run folders. No checkpoints.

## Notes
1. **Commit vs working tree.** `git.commit` is HEAD at launch. `0a9ef5d` (reward shaping, hacking
   metrics, generalization evaluator) was committed at 12:19 UTC, while the PPO chain ran
   (s0 11:22–12:00, s1 12:00–12:31, s2 12:31–12:57 UTC). The s0/s1 `summary.json` already contain
   the `reward` / `hacking` blocks of that code, so they ran from an uncommitted working tree whose
   trainer code matches `0a9ef5d` in the parts that write those blocks; it is not proven identical.
2. PPO `summary.json` say `run_name: ppo_basic_1-1_s<s>` (the trainer builds the name from its
   settings); the folder name `ppo_default_1-1_s<s>` is the run name used here.
3. The first eval point of DDQN (10k, right after burn-in) and of PPO s0/s2 (50k) are identical
   (mean max_x 336.8, return 234.5): an untrained/near-constant "always right" policy under the same
   perturbation seed gives the same episodes. Not a bug, a property of the paired eval seed.
4. PPO s0 ran slower than s1/s2 (535 vs 648/788 training steps/s) with the same settings; the
   cause was not checked (no other training ran at that time per `progress.txt`; other PC load was
   not logged).
5. Single eval points are noisy (10 episodes, 9–10 distinct): DDQN s0 jumps 792 → 1606 → 1045 over
   its last three points. Use the pooled last-3 number, not a single point.
