# Stage 5 — Report + talk

Status: 🟡 outline · Owner: everyone writes, Baruh/Michel approve the submission · Plan:
[`../../reports/final-report-outline.md`](../../reports/final-report-outline.md)

## Goal
Turn the stage reports into the final deliverables required by `final_project_guideline.pdf`
(summary in [project-background.md](../../docs/agent-instructions/project-background.md)):

1. **Written report**, 8–20 pages excluding references, Arial 12, 1.5 line spacing, 1-inch
   margins, with the sections overview, problem formulation, methodology (incl. hyperparameter
   tuning), results, discussion, conclusion. Target 16–18 pages.
2. **Reproducible code**: clean, commented, under version control, with clear run instructions.
3. **15-minute talk** (slides; demo as pre-recorded clips only).

## Inputs (must exist before writing the results sections)
| Input | From | Folder |
|---|---|---|
| MDP, preprocessing, floor, DDQN port | stage 1 | [`../stage-1-baseline/`](../stage-1-baseline/RUN.md), [`../../reports/stage-1-baseline/`](../../reports/stage-1-baseline/) |
| DQN vs PPO curves and final metrics (≥ 3 seeds) | stage 2 | [`../stage-2-dqn-vs-ppo/`](../stage-2-dqn-vs-ppo/README.md) → `reports/stage-2-dqn-vs-ppo/` |
| Default vs shaped reward, hacking check, tuning | stage 3 | [`../stage-3-reward-shaping/`](../stage-3-reward-shaping/README.md) → `reports/stage-3-reward-shaping/` |
| Zero-shot 1-1 → 1-2 | stage 4 | `stage-4-generalization/` (not created yet) → `reports/stage-4-generalization/` |

## Deliverables
| Deliverable | Draft location (any member, branch + PR) | Final location |
|---|---|---|
| Report outline (sections, page budget, evidence map, figures, references, grading map, talk plan) | [`reports/final-report-outline.md`](../../reports/final-report-outline.md) | stays in `reports/` |
| Report draft (source + PDF) | `reports/stage-5-report/` | `public/submissions/` 🔒 |
| Figures (PNG < 1 MB, made by one plotting script from committed `metrics.csv`) | `reports/stage-5-report/figures/` | embedded in the report |
| Slide deck | `reports/stage-5-report/` | `public/submissions/` 🔒 |
| Demo clips (MP4) | off git, see [ASSETS.md](../stage-0-environment/ASSETS.md) | linked from the slides |
| Reproducible README (how to install, run every stage, regenerate every figure) | repo `README.md` + stage `RUN.md` files | repo |

## Exit criteria
- Every figure and table in the report is generated from files committed under
  `public/experiments/` (no hand-copied numbers), and each experiment record has its commit hash.
- The reproducibility checklist below passes from a clean clone on at least one machine that
  did not produce the runs.
- The report is within 8–20 pages (excluding references) in the required format, has one
  heading per required section, and covers every row of the grading map in the outline (§7).
- The talk is rehearsed to ≤ 14 minutes.
- The final report and slides are written to `public/submissions/` **only after Baruh or Michel
  approves** (see below).

## Reproducibility checklist (from a clean clone)
Run on a machine that did not produce the results, with no cached venv, checkpoints or run
folders. Tick every line in the stage-5 PR description.

1. [ ] `git clone` the repo, `git checkout <final commit>`; the commit hash matches the one
       printed on the report's title page.
2. [ ] Create a fresh venv **outside the repo** (Python 3.13; 3.14 is fine on ROCm) and install
       the matching requirements file (`requirements-cu126.txt`, `requirements-rocm.txt`, or
       `requirements-common.txt` + the CPU torch wheel), following
       [`../stage-0-environment/README.md`](../stage-0-environment/README.md). The ROMs ship with
       gym-super-mario-bros; nothing else is downloaded.
3. [ ] `python public/project/scripts/smoke_test.py` passes (finite loss).
4. [ ] `PYTHONPATH=public/project/src python -m baseline_ddqn.selftest` passes (and the
       self-tests of any stage-2/3 packages, if they have one).
5. [ ] The tiny DDQN check from [`../stage-1-baseline/RUN.md`](../stage-1-baseline/RUN.md) §2
       writes `metrics.csv` + `summary.json` into its `--out` folder and stops cleanly when an
       `<out>/STOP` file is created.
6. [ ] The floor reproduces exactly: `eval_baselines.py` with seeds 0, 1, 2 (RUN.md) gives the
       stage-1 numbers (Random pooled mean max_x 661.7, Always-Right 296). The emulator is
       deterministic, so these must match to the digit.
7. [ ] One short run per main configuration (stage 2: DQN and PPO; stage 3: each reward
       variant; stage 4: the 1-2 evaluation) starts from the command written in its stage folder
       and writes the listener outputs. Full-length re-runs are not required; one seed of one
       configuration at the full budget is a bonus.
8. [ ] The plotting script regenerates every report figure from `public/experiments/`; diff the
       PNGs (or the tables) against the ones in the report.
9. [ ] Every experiment record cited in the report has a config (algo, reward variant, level,
       seed, total steps, commit hash), per [conventions.md](../../docs/agent-instructions/conventions.md).
10. [ ] No absolute paths, API keys, or machine-specific settings in the code or the READMEs;
        heavy outputs (checkpoints, videos, replay buffers) are not in git.
11. [ ] The repo `README.md` explains install → run → plot in under one page and links every
        stage's `RUN.md`.

## 🔒 `public/submissions/` is locked
Only the final report and slide deck go to `public/submissions/`, and only through a PR approved
by **Baruh or Michel**. Agents ask before **every** write there, even a typo fix
([conventions.md](../../docs/agent-instructions/conventions.md),
[compute.md](../../docs/agent-instructions/compute.md)). All drafts live in
`public/reports/stage-5-report/` until then.

## Open items
- Deadline not published yet ([project-background.md](../../docs/agent-instructions/project-background.md)).
- Section authors not assigned (roles are "proposed, not final").
- Report template (Word / Google Docs / LaTeX) not chosen; whichever it is must enforce Arial 12,
  1.5 spacing, 1-inch margins.
