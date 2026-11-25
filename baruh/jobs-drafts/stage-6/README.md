# Stage-6 job drafts (NOT submitted)

Job files for stage 6 (novelty), plan and hypotheses in
[`public/stages/stage-6-novelty/README.md`](../../../public/stages/stage-6-novelty/README.md). Format as
in `../stage-3/README.md`; deliberately **outside `baruh/comms/to-compute/`** and with the two safety
catches `status: draft` and `commit: TBD`. Baruh's choice: all on Alon's node, in this order.

| Order | Files | What | Rule | Budget / estimate |
|---|---|---|---|---|
| 0 | `0e_eval_stage2_ppo_baseline.md` | stage 4 on the reused PPO scale-1.0 baseline (no 1-2 numbers yet) | any time | 2h / 10–30 min |
| 1 | `1_s6_ddqn_aug_s{0,1,2}.md` + `1e_eval_s6_ddqn_aug.md` | DDQN + `--aug shift --aug-pad 4` | 3 at once | 6h / 2.2–2.6 h |
| 2 | `2_s6_ddqn_starts_s{0,1,2}.md` + `2e_eval_…` | DDQN + `--train-start-mode mixed --train-random-start-max 30` | 3 at once | 6h / 2.2–2.4 h |
| 3 | `3_s6_ddqn_sticky25_s{0,1,2}.md` + `3e_eval_…` | DDQN + `--train-sticky 0.25` | 3 at once | 6h / 2.2 h |
| 4 | `4_s6_ddqn_all_s{0,1,2}.md` + `4e_eval_…` | DDQN + all three | 3 at once | 6h / 2.2–2.6 h |
| 5 | `5_s6_ppo_nr_s{0,1,2}.md` + `5e_eval_…` | PPO scale 1.0 + `--normalize-reward` | one at a time | 2h / 30–40 min |
| 6 | `6_s6_ppo_noadv_s{0,1,2}.md` + `6e_eval_…` | PPO scale 1.0 + `--no-normalize-advantage` | one at a time | 2h / 30–40 min |
| 7 | `7_s6_ppo_rs15_noadv_s{0,1,2}.md` + `7e_eval_…` | PPO scale 1/15 + `--no-normalize-advantage` (control) | one at a time | 2h / 30–40 min |

Total ≈ 15–21 h of node time (DDQN 4 batches × ≈ 2.2 h, PPO 9 × ≈ 30 min, 8 evals × 10–40 min).
Every training command is the stage-2 node command (`--fast-layers --fused-adam --device cuda`,
eval every 50k × 10 episodes, seed 1000) plus `--run-name`, `--snapshot-every 100000` and the stage-6
flags; all 28 commands were parsed with the branch's `train_baseline_ddqn` / `train_ppo` /
`eval_generalization` parsers (2026-11-24). The baselines are reused, not rerun:
DDQN `stage2_ddqn_s0-2`, PPO 1.0 `stage2_ppo_s0-2`, PPO 1/15 `alt9_ppo_rs15_s0-2`.

## Before sending
1. The stage-6 code (branch `baruh/novelty`) is merged; its sha goes into `commit:` of every file.
2. Replace the `{runs}` placeholders in the eval jobs with the run folders as the node exposes them.
3. Copy each file to `baruh/comms/to-compute/YYYY-MM-DDTHHMM_<run-name>.md`, `status: open`; at
   most 10 open jobs (one DDQN batch = 3 jobs, then its eval).
