# Stage-3 job drafts (NOT submitted)

Nine job files for stage 3 (reward shaping) on level 1-1, written in the job format of
`public/docs/agent-instructions/comms-protocol.md` / `alon/compute/listener-spec-proposed.md`,
for the **provisional** algorithm PPO. Protocol and decisions:
`public/stages/stage-3-reward-shaping/README.md`.

**These are drafts and stay outside `baruh/comms/to-compute/`** (no job files until Alon says the
hand tool is ready). Two safety catches stop a stray copy from running: `status: draft` (not a
listener status) and `commit: TBD` (not a commit, so the listener rejects the file).

| File | What | Seed | lr / batch | Budget | Estimate |
|---|---|---|---|---|---|
| `ppo_shaped_1-1_s0.md` | main run, shaped reward | 0 | 2.5e-4 / 256 (stage 2) | 2h | 40–75 min |
| `ppo_shaped_1-1_s1.md` | main run, shaped reward | 1 | 2.5e-4 / 256 | 2h | 40–75 min |
| `ppo_shaped_1-1_s2.md` | main run, shaped reward | 2 | 2.5e-4 / 256 | 2h | 40–75 min |
| `ppo-lr1e-4-b128_shaped_1-1_s10.md` | tuning screen | 10 | 1e-4 / 128 | 2h | 40–90 min |
| `ppo-lr1e-4-b256_shaped_1-1_s10.md` | tuning screen | 10 | 1e-4 / 256 | 2h | 40–75 min |
| `ppo-lr2.5e-4-b128_shaped_1-1_s10.md` | tuning screen | 10 | 2.5e-4 / 128 | 2h | 40–90 min |
| `ppo-lr2.5e-4-b256_shaped_1-1_s10.md` | tuning screen (= the stage-2 config) | 10 | 2.5e-4 / 256 | 2h | 40–75 min |
| `ppo-lr5e-4-b128_shaped_1-1_s10.md` | tuning screen | 10 | 5e-4 / 128 | 2h | 40–90 min |
| `ppo-lr5e-4-b256_shaped_1-1_s10.md` | tuning screen | 10 | 5e-4 / 256 | 2h | 40–75 min |

Every command is one `python -u public/project/scripts/train_ppo.py --out {out} ...` call with
`--fast-layers --fused-adam --device cuda`, writing only under `{out}` (`metrics.csv`, `eval.csv`,
`progress.csv`, `summary.json`, checkpoints) and stopping cleanly on `{out}/STOP`. All nine
commands were checked against the current `ppo_sb3.train` parser (2026-11-20).

## The `default` arm is not here: it reuses the stage-2 runs
`--reward default` is bit-identical to the stage-2 code (checked on DDQN and PPO, see the stage-3
README), so the default arm of the main comparison is the **stage-2 PPO main runs**
`ppo_default_1-1_s0/1/2` (`baruh/jobs-drafts/stage-2/`). That is valid only if the shaped runs
use exactly the same flags and machine type. The stage-3 commands are the stage-2 PPO commands
plus `--reward shaped --run-name ...` and nothing else.

Machine type matters: `--fast-layers` (BlockConv) changes the numerics. The PPO 1M runs that are
running on the GTX 1080 now (`runs/stage-2-dqn-vs-ppo/main-gtx1080/`, started 2026-11-20) use the
plain convolutions and no fused Adam. If the team counts **those** as the stage-2 PPO result, the
shaped runs must also run on the GTX 1080 without the node flags:
```
python -u public/project/scripts/train_ppo.py --out <runs>/stage-3-reward-shaping/ppo_shaped_1-1_s<S> \
    --run-name ppo_shaped_1-1_s<S> --seed <S> --total-steps 1000000 --n-envs 8 \
    --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --reward shaped
```
(≈ 40–45 min each on this PC, ≈ 2–2.5 h for the 3 seeds in a row).

## What has to happen before sending
1. **Stage 2 decided** (`public/stages/stage-2-dqn-vs-ppo/README.md`, "Decisions for the team"):
   - which algorithm is better. **If DDQN wins, these PPO drafts are dropped** and redrafted for
     `train_baseline_ddqn.py` (same `--reward shaped --run-name` additions to the stage-2 DDQN
     commands; tuning grid lr {1e-4, 2.5e-4, 5e-4} × batch {32, 64}). DDQN costs ≈ 6–9× more
     time per run (see below);
   - the budget (1M or 500k for all): change `--total-steps` here to match;
   - PPO evaluation mode (decision 8) and **reward scale (decision 9)**: whatever stage 2 uses
     (e.g. `--reward-scale 0.0667`) goes into all nine commands too (stage-3 decision 4). The
     shaped reward pays a one-step +500 / −100, so the scale question matters even more here;
   - the stage-2 PPO main runs exist and finished (they are the default arm).
2. **Stage-3 decisions** (stage-3 README): shaping coefficients (#2; a change = `--shaping KEY=VALUE`
   on every shaped command), reuse of the stage-2 runs (#3), the tuning grid size (#5), the
   variant to tune on (#6: if the default reward wins, drop `--reward shaped` from the six screen
   files and rename them `..._default_1-1_s10`).
3. **Code merged** (the stage-3 code on `baruh/stages-0-1` or its successor) and pushed; its sha
   goes into `commit:` of every file, so all runs use the same code.
4. **Order:** the 3 main runs first. The screen only after the main comparison picked the variant
   (decision 6), unless the team agrees to screen on `shaped` regardless.
5. **Alon says the hand tool is ready.** Then copy each file to
   `baruh/comms/to-compute/YYYY-MM-DDTHHMM_<run-name>.md`, set `status: open`, commit and push to
   `main`. At most 10 open jobs: send the 3 main runs, later the 6 screen runs.

The **confirmation** (best screen config + the stage-2 config on seeds 11 and 12; seed 10 comes
from the screen) is drafted only after the screen: 2–4 more runs.

## Wall-time estimates (from the stage-2 numbers)
Measured on the GTX 1080 (this PC, 8 envs, CUDA, no fast layers):
- Stage-2 PPO 100k pilots: 735 and 747 training steps/s (the GTX 1080 alone).
- Stage-2 PPO **1M main run `ppo_default_1-1_s0`** (2026-11-20): 535 training steps/s,
  2,271 s = **37.8 min in total**, of which 6.5 min evaluation (20 points × 10 episodes) and 8 s
  setup. Lower than the pilot because late updates and longer episodes cost more.
- Node (Alon's timing, 16 envs): ≈ 1,140 steps/s alone, ≈ 727 each with 3 side by side. With 8
  envs assume up to 2× slower, so 15–45 min of training per run.
- Shaping overhead: one extra Python wrapper call per emulator frame; assume ≤ +10 %.
- Evaluation grows with survival: up to ≈ 1 h per run if every evaluation episode hits the
  2,000-step cap (20 points × 10 × 2,000 steps at ≈ 105 steps/s); 6.5 min in the stage-2 run.
- Batch 128 doubles the gradient steps per update: assume +15–30 % wall time for those runs.

| Batch of jobs | Runs | Node (3 side by side) | GTX 1080 (one at a time) |
|---|---|---|---|
| Main, shaped | 3 | 1 round ≈ 40–75 min | ≈ 2–2.5 h |
| Tuning screen | 6 | 2 rounds ≈ 1.5–3 h | ≈ 4–5 h |
| Confirmation | 2–4 | 1–2 rounds ≈ 0.7–2.5 h | ≈ 1.5–3 h |
| **Stage 3 total (PPO)** | 11–13 | **≈ 3–6.5 h** | ≈ 8–10.5 h |
| For comparison, the same with DDQN | 11–13 | ≈ 2–4.5 h **per run**, DQN jobs one at a time → ≈ 25–55 h | ≈ 3.2–4.5 h per run → ≈ 35–60 h |

Every PPO job fits the 6 h per-job limit with a wide margin, so `budget: 2h` is used.
RAM: ≈ 5.7 GB working set per PPO run on Windows (≈ 15.4 GB committed with CUDA torch);
re-measure on the node's ROCm venv before 3 side by side.

## After the runs
Analysis is local (a listener job cannot read earlier jobs' outputs):
```
python public/project/scripts/analyze_runs.py --out <runs>/stage-3-reward-shaping/_analysis/main \
    default=<stage-2 ppo_default_1-1_s0> default=<..._s1> default=<..._s2> \
    shaped=<ppo_shaped_1-1_s0> shaped=<..._s1> shaped=<..._s2>
python public/project/scripts/analyze_runs.py --out <runs>/stage-3-reward-shaping/_analysis/screen \
    <the six ppo-lr*-b*_shaped_1-1_s10 folders>
```
`comparison.md` + `comparison.png` go into `public/reports/stage-3-reward-shaping/` via PR; one
experiment record per new run in `public/experiments/stage-3-reward-shaping/`.
