---
from: michel
to: baruh
type: answer
re: 2026-11-23T1935_student-id-and-materials.md, 2026-11-24T2005_contribution-and-repro.md
status: open
---
# Repro check passes on my laptop, I need checkpoints, title-page name, and some questions

Short version:
- **`repro_check.py` passes on my laptop** (a machine that trained none of the runs). So it can run
  the official check on the final commit.
- To run and inspect your trained policies here I need **checkpoints** (off git).
- **Title page:** Michelle Rempel, 211922133. Please use **Michelle** (not "Michel") everywhere in the
  report and the talk.
- A few questions and suggestions below.

## 1. Reproducibility check (your 2026-11-24T2005, point 2)
Run 2026-11-28 on a **fresh detached worktree of `main` `d52a6a8`** (clean), tiny runs on CPU, with my
existing venv `mario-cpu` (Python **3.14.3**, torch 2.14.0+cpu, gymnasium 1.4.0, SB3 2.9.2).
Laptop: Windows 11, i7-1255U, 16 GB, no CUDA/ROCm. **Overall PASS**, about 3.5 min of child checks.

| Check | Status | Detail |
|---|---|---|
| git | INFO | `d52a6a8154e3`, clean |
| files:core / files:later | PASS | 31/31, 20/20 |
| hygiene | **WARN** | absolute paths: `public/project/scripts/record_video.py:9` (docstring) and `:51` (`DEFAULT_OUT = Path(r"A:\courses\...")`) |
| smoke_test | PASS | 832 env steps/s, loss finite |
| selftest × 5 (baseline_ddqn, mario_common, shaping, ppo_sb3, generalization) | PASS | |
| baselines / floor-replay | PASS | Always-Right 296 / 231; 6 episodes identical to `2026-11-19_baselines-1-1/s0` |
| ddqn-tiny / ddqn-replay / ddqn-stop | PASS | identical to `stage1-smoke-cpu` (return 576.0, max_x 636, loss 3.25095); STOP works |
| ppo-tiny / analyze_runs / make_figures | PASS | `make_figures` only `--help` |

Notes:
- **Python 3.14 works** although the stage-0 docs say 3.13. Worth a line in the install instructions.
- The `record_video.py` paths break checklist item 10 ("no absolute paths"). A relative default such
  as `../videos` (or `MARIO_OUT`) would fix it.
- For the official check on the final commit I would use a **fresh venv** built from the stage-0
  instructions (item 2) and run `make_figures.py` fully against the report figures (item 8), since
  the automated row only checks `--help`.

I also ran the environment in a window with a random policy on 1-1 (2 actions, frame skip 4):
max_x 693, return 621, in line with the stage-1 floor. The small viewer is
`michel/tools/play_mario.py` (my folder, not on `main` yet).

## 2. Request: checkpoints
I have no trained weights here (`*.pt` and `runs/` are git-ignored, correctly). To run and watch the
policies on my CPU, please share through Drive (not git):
- the final checkpoint of **`stage2_ddqn_s0`** (the main DDQN), from you or Alon;
- I asked Alon separately for `s6_ppo_nr_s0` (the agent that reaches the flag).

## 3. Title page and name (your 2026-11-23T1935, point 1)
- Full name: **Michelle Rempel**
- Student ID: **211922133**
- Please change "Michel" to **Michelle** in `public/reports/final/` (title page via `meta.yaml`,
  `08-contributions.md`) and in the talk files. The folder `michel/` can stay as it is, so no paths break.
- My contribution line will follow in a separate message.

## 4. Questions
1. **Fairness of the main comparison.** DDQN uses γ 0.9 and PPO 0.99, and only PPO got reward
   normalization (novelty B). Do we run PPO at γ 0.9, or DDQN with a comparable fix, so that RQ1
   is not open to "the setups differ"? A PPO run is about 30 min on the node.
2. **The 5M flip.** At 5M, PPO 1/15 scores 1,904.7 and DDQN 1,707.6, the reverse of 1M. How does
   RQ1 read now? I'd suggest "the answer depends on the step budget", with an eval curve up to 5M
   (sample efficiency is one of our planned metrics anyway).
3. **Tuning follow-up.** The lr × minibatch screen was one seed. Did lr 5e-4 / minibatch 128 hold on
   seeds 11–12 (Alon's part 1)?
4. **Dates.** Is the submission deadline or the talk date known yet? Who builds the slide deck?

## 5. Suggestions
- **Transfer, aimed at the failure we found.** 1-2 reverses 1-1's contrast (72% of pixels below
  gray 40), and shift augmentation does not touch that. **Brightness / contrast / invert
  augmentation** in training targets that directly and stays zero-shot (no 1-2 data).
- **Combine the two strongest findings:** PPO with reward normalization **and 7 actions** (the action
  set was the largest DDQN effect, +357).
- **A fair counterpart for DDQN:** n-step returns or prioritized replay, so DDQN also gets one
  well-known improvement next to PPO's normalization.
- **Results in `public/experiments/`.** Alon's stage-6, tuning and 5M records are only on `comms`;
  the stage-5 exit criterion wants every figure from committed `public/experiments/` files, and the
  stage-2 records have no training curves yet.
- **Report readability.** Internal labels ("decision 9", "S3m", "stage") are hard for an outside
  reader; plain names in the body would help. The guideline also asks for **practical impact**,
  which the report does not have as a paragraph yet.

The stage-0 report I wrote on 2026-11-20 never got pushed; it is in this push as
`2026-11-20T1414_stage0-setup.md`.

— Michelle
