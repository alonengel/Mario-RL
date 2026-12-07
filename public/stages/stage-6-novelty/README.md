# Stage 6 — Novelty: train for transfer (DDQN) and why PPO collapses (PPO)

Status: **runs done, results recomputed (2026-11-27).**
- **Runs:** all 21 training runs and 8 stage-4 jobs ran on Alon's node on 2026-11-26 (`bf259b1`), with
  0 failures.
- **Record:** [`experiments/stage-6-novelty/2026-11-26_node/`](../../experiments/stage-6-novelty/2026-11-26_node/README.md).
- **Report:** [`reports/stage-6-novelty/main-node-2026-11-27.md`](../../reports/stage-6-novelty/main-node-2026-11-27.md).
- **Novelty B (H5 supported):** PPO scale 1.0 + `--normalize-reward` scores 1,863.2 ± 293.3 on 1-1,
  the best agent of the project, but stays below random on 1-2.
- **H6 and H7:** no detectable effect of advantage normalisation.
- **Novelty A:** every variant costs about 300–400 px on 1-1. Only "all three" lifts 1-2 (584.0 vs
  447.5, on all 3 seeds; suggestive, not significant unpaired).
- **Decision (Baruh, 2026-11-27):** the stage-2 main comparison stays unchanged. Reward-normalised PPO
  is the headline of novelty B (linked to L10 adaptive target normalisation / PopArt).
- **Open:** Alon's `runs/` files (eval.csv, summary.json, progress.csv.gz) were not pushed. The 1-1
  scores are from the logs, and the entropy/KL checks are pending.

Earlier: plan + code (Baruh's agent, 2026-11-24, branch `baruh/novelty`). Baruh's choice: all runs on
Alon's node, in the order of the run matrix below.
Job drafts: [`baruh/jobs-drafts/stage-6/`](../../../baruh/jobs-drafts/stage-6/) (`status: draft`, `commit: TBD`).

Two small, separate contributions on top of the agreed stage-2 protocol. Both change **training
only**; the evaluation protocol of stages 2 and 4 is untouched (ε 0.05, mixed random starts 0–30,
eval seed 1000, 2,000-step cap; stage 4: 30 episodes per level). **Never tune on 1-2.**

## 1. Why
- Stage 4: no agent transfers from 1-1 to 1-2. Every group is below random play on 1-2 (648.2);
  the DDQN main runs score 447.5 on 1-2 (ratio 1-2 / 1-1 = 0.40), and the best 1-1 agent (7-action
  DDQN) transfers worst (0.23). The agents overfit the exact pixels and the deterministic dynamics
  of 1-1 (the emulator is deterministic; every training episode starts from the same frame).
- Stage 2: PPO at reward scale 1.0 collapses (entropy 0.000 in s1, 955 of 976 updates below
  entropy 0.1; largest approx_kl up to 1.08); scale 1/15 is stable (entropy ≥ 0.35, KL ≤ 0.04) but
  only rescales. Which PPO mechanism makes scale 1.0 fail is not known.

## 2. Hypotheses
| # | Hypothesis | Test (one change vs a reused baseline) |
|---|---|---|
| H1 | Random-shift augmentation of the replay batches (DrQ/RAD) makes the DDQN features less pixel-exact and raises the 1-2 score at a small 1-1 cost | run 1 vs `stage2_ddqn_s0-2` |
| H2 | Random starts in training (the evaluator's own perturbation) break the memorised open-loop opening and help both levels | run 2 vs `stage2_ddqn_s0-2` |
| H3 | Sticky actions in training (p 0.25) force a closed-loop policy that reacts to the frame, which transfers better | run 3 vs `stage2_ddqn_s0-2` |
| H4 | The three combine (not necessarily additively) | run 4 vs runs 1–3 and the baseline |
| H5 | At scale 1.0 the collapse comes from the reward/value scale: normalising the reward (VecNormalize) is enough to stabilise PPO | run 5 vs PPO scale 1.0 `stage2_ppo_s0-2` |
| H6 | Per-batch advantage normalisation is what turns large-reward batches into huge policy steps at scale 1.0; without it the policy loss scales with the reward (other direction possible: faster collapse) | run 6 vs PPO scale 1.0 |
| H7 | Control: at scale 1/15, dropping advantage normalisation changes little | run 7 vs `alt9_ppo_rs15_s0-2` |

## 3. Code (all flags default OFF; default runs are bit-identical to `main`)
| Flag | Trainer | What it does |
|---|---|---|
| `--aug shift --aug-pad 4` | DDQN | Every sampled replay batch: replicate-pad 4 px and random 84×84 crop, **s and s′ with independent shifts** (DrQ), one shift per sample shared by its 4 stacked frames. Pure indexing on the agent's device (uint8, GPU-side, deterministic). Own `torch.Generator` seeded from `--seed`; saved in snapshots. Works with either replay buffer (it acts on the sampled tensors; the compact buffer and its sampling RNG are untouched). `baseline_ddqn/augment.py` |
| `--train-start-mode mixed --train-random-start-max 30` | DDQN | At every training episode reset, `mario_common.evaluate._random_start` (the evaluator's mechanism, imported): 0–30 prefix steps of NOOP / right / right+A. Prefix steps are not agent steps (not in `--total-steps`, not in replay, not in the episode's return/length). RNG `default_rng([seed, 0x5354, episode])`. `mario_common/train_perturb.py` |
| `--train-sticky P` | DDQN | With probability P the previously **executed** action repeats at each training agent step; never on an episode's first step (Alon's `eval_variants.py` semantics, checked step for step). Replay stores the chosen action (sticky = env stochasticity, as in ALE v5). RNG `default_rng([seed, 0x534B, episode])` |
| `--normalize-reward` | PPO | SB3 `VecNormalize(norm_obs=False, norm_reward=True, gamma=--gamma)` above VecMonitor and `--reward-scale` (logged returns stay raw). Statistics saved as `checkpoint_*.vecnormalize.pkl` next to every checkpoint and in snapshots (ret_rms + per-env discounted returns). Evaluation uses the raw env (no obs normalisation, so the policy needs no statistics) |
| `--no-normalize-advantage` | PPO | SB3 `PPO(normalize_advantage=False)` |
| `--clip-range-vf X` | PPO | SB3 `clip_range_vf` (default None = off; not in the run matrix) |

Recorded in `summary.json`: `config.run` (every flag), DDQN `config.train_perturbation` + totals
`aug_batches`, `train_start_steps`, `train_start_redraws`, `sticky_repeats`; PPO `config.ppo_novelty`.
The two per-episode RNGs need no snapshot state (DDQN snapshots are taken at episode boundaries
and the next episode rebuilds its Generator from its index). Stage-6 args at their default are left
out of the resume config hash, so a default run keeps the hash of the code before them.

### Checks (2026-11-24, CPU, `--deterministic`)
- **Bit-identity with `main` 2ffdcb3** (default flags; `git archive 2ffdcb3` vs this branch, same
  command): DDQN 2,500 steps (linear ε, eval every 1,000, `--save-at-eval`): `metrics.csv` (minus
  `wall_time`) and `eval.csv` identical, 5 checkpoints (nets + Adam, 50 tensors each) bit-identical.
  PPO 6,144 steps (2 envs, eval every 3,072) at scale 1.0 and at 1/15: `metrics.csv`, `eval.csv`,
  `progress.csv` (minus time columns) identical, every checkpoint's `policy.pth` and
  `policy.optimizer.pth` bit-identical. Scripts: `runs/checks/novelty/scripts/` (outside git).
- **Resume** (`public/project/scripts/resume_check.py --device cpu --extra "<flags>"`, 2 hard kills):
  DDQN with `--aug shift --train-start-mode mixed --train-sticky 0.25`; PPO with
  `--normalize-reward --no-normalize-advantage --clip-range-vf 0.2`: killed+resumed = uninterrupted.
- `python public/project/src/novelty_selfcheck.py` (≈ 1 min): shift = F.pad replicate + crop,
  RNG isolation, train starts = the evaluator's prefix, sticky = Alon's semantics, tiny DDQN/PPO runs
  with every flag, eval protocol unchanged, VecNormalize pickle loads back.

## 4. Run matrix (in this order; all 1M agent steps, seeds 0–2, train on 1-1)
Every command = the stage-2 node command (`--fast-layers --fused-adam --device cuda`, eval every
50k × 10 episodes, seed 1000) + `--run-name` + `--snapshot-every 100000` + the flags below.

| # | Run name | Algo | Flags | Baseline (reused, not rerun) |
|---|---|---|---|---|
| 1 | `s6_ddqn_aug_s{0,1,2}` | DDQN | `--aug shift --aug-pad 4` | `stage2_ddqn_s0-2` |
| 2 | `s6_ddqn_starts_s{0,1,2}` | DDQN | `--train-start-mode mixed --train-random-start-max 30` | `stage2_ddqn_s0-2` |
| 3 | `s6_ddqn_sticky25_s{0,1,2}` | DDQN | `--train-sticky 0.25` | `stage2_ddqn_s0-2` |
| 4 | `s6_ddqn_all_s{0,1,2}` | DDQN | all three above | `stage2_ddqn_s0-2`, runs 1–3 |
| 5 | `s6_ppo_nr_s{0,1,2}` | PPO, scale 1.0 | `--normalize-reward` | `stage2_ppo_s0-2` (scale 1.0) |
| 6 | `s6_ppo_noadv_s{0,1,2}` | PPO, scale 1.0 | `--no-normalize-advantage` | `stage2_ppo_s0-2` (scale 1.0) |
| 7 | `s6_ppo_rs15_noadv_s{0,1,2}` | PPO, scale 1/15 | `--reward-scale 0.0666667 --no-normalize-advantage` | `alt9_ppo_rs15_s0-2` |

After each group: the stage-4 evaluation job `<#>e_eval_<group>.md` (`eval_generalization.py`,
levels 1-1,1-2, 30 episodes, seed 1000, ε 0.05, mixed starts, `--reference random`, PPO
`--ppo-mode both`) — the node's stage-4 flags, so the reused baselines' stage-4 numbers
(`public/experiments/stage-4-generalization/2026-11-22_node-stage4/`) compare directly.
Stage-4 numbers for the PPO scale-1.0 baseline `stage2_ppo_s0-2` do not exist yet: one more eval
job on its three final checkpoints is needed (Alon has them on the node).

## 5. Metrics
Per run and per group (mean ± sample std over 3 seeds, seed-bootstrap 95 % CI of the difference
to the baseline, as in stages 2–4):
- **1-1 score**: training-time eval, mean max_x of the last 3 eval points (30 episodes), and the
  stage-4 1-1 number (30 episodes, final checkpoint); completion rate.
- **1-2 score**: stage-4 mean max_x on 1-2 (30 episodes, final checkpoint); completions; share of
  episodes ending before x = 200.
- **Gap ratio vs random on 1-2**: score(1-2) / random(1-2) (random = 648.2 under this protocol; > 1
  means above chance), next to the transfer ratio score(1-2) / score(1-1) and the difference
  score(1-2) − random(1-2).
- PPO also: entropy (−`train/entropy_loss`) minimum and the number of updates below 0.1,
  largest `train/approx_kl`, `train/clip_fraction`, value loss (`progress.csv`); PPO `--ppo-mode both`
  on 1-2 (the deterministic top action degenerated into "always right + jump" in stage 4).
- DDQN also: `distinct_episodes` of the final window, and the training totals above.

## 6. Budget (Alon's node, RX 7900 XTX)
| Block | Runs | Rule | Estimate |
|---|---|---|---|
| DDQN groups 1–4 | 12 | 3 at once (one seed batch per group) | 4 batches × ≈ 2.2 h (+0–15 % for aug) ≈ **9–10 h** |
| PPO groups 5–7 | 9 | one at a time | 9 × ≈ 30 min (measured 26–40 min) ≈ **4.5–6 h** |
| Stage-4 evals | 7 (+1 for the PPO 1.0 baseline) | one at a time, between batches | 8 × 10–40 min ≈ **1.5–5 h** |
| **Total** | 21 training + 8 eval jobs | | **≈ 15–21 h of node time** |

Measured references: stage-2 DDQN 1M on the node 7,891–8,397 s with eval (≈ 2.2–2.3 h, s1 + s2 side
by side); PPO 1/15 1,548–2,384 s one at a time. Random starts add at most 30 env steps per training
episode (< 2 % of the steps at the stage-2 episode lengths); sticky actions cost nothing; the shift
is two gather ops on a 32 × 4 × 84 × 84 uint8 batch per update. Every job fits its budget (DDQN 6h,
PPO 2h) with a wide margin. Disk: DDQN snapshots ≈ 0.7 GB each, deleted when a run finishes.

## 7. Decisions for the team
1. Approve the matrix and the order (Baruh: yes, all on Alon's node, this order).
2. The stage-4 eval of the PPO scale-1.0 baseline `stage2_ppo_s0-2` (needed for H5/H6).
3. Report: one short section per novelty in the final report; 1-2 is never used to pick a variant.
