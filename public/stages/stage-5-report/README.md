# Stage 5 — Report + talk

Status: 🟡 drafting (outline, talk plan and reproducibility checker ready; results wait for stages 2–4) · Owner: everyone writes, Baruh/Michelle approve the submission · Plan:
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
| Report draft (source + PDF) | `reports/final/` (sections in `reports/final/sections/`) | `public/submissions/` 🔒 |
| Figures (PNG < 1 MB, made by one plotting script from committed `metrics.csv`) | `reports/final/figures/` (script `public/project/scripts/make_figures.py`, planned) | embedded in the report |
| Talk (slide-by-slide plan, minute budget, speaker notes) → slide deck | [`reports/final/talk/slides.md`](../../reports/final/talk/slides.md), deck routes in [`talk/README.md`](../../reports/final/talk/README.md) | `public/submissions/` 🔒 |
| Demo clips (MP4) | off git, see [ASSETS.md](../stage-0-environment/ASSETS.md); clip list in `slides.md` slide 12 | linked from the slides |
| Reproducibility checker | [`public/project/scripts/repro_check.py`](../../project/scripts/repro_check.py), see [below](#automated-check-repro_checkpy) | repo |
| Reproducible README (how to install, run every stage, regenerate every figure) | repo `README.md` + stage `RUN.md` files | repo |

Earlier drafts of this table named `reports/stage-5-report/`; the drafts now live in
`reports/final/` (one folder for the report, its figures and the talk).

## Exit criteria
- Every figure and table in the report is generated from files committed under
  `public/experiments/` (no hand-copied numbers), and each experiment record has its commit hash.
- The reproducibility checklist below passes from a clean clone on at least one machine that
  did not produce the runs.
- The report is within 8–20 pages (excluding references) in the required format, has one
  heading per required section, and covers every row of the grading map in the outline (§7).
- The talk is rehearsed to ≤ 14 minutes.
- The final report and slides are written to `public/submissions/` **only after Baruh or Michelle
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

Items 3–5, the floor half of 6, a short form of 7 (DDQN + PPO), 8 (once `make_figures.py`
exists) and the code half of 10 are automated by `repro_check.py` (next section). Items 1, 2, 9,
11 and the full stage-3/4 runs of 7 stay manual.

## Automated check: `repro_check.py`
Given a checkout, it checks the files, runs every self-test, the 2-episode floor and tiny DDQN and
PPO runs into a scratch folder, and prints a PASS/FAIL table. It only reads the checked repo; all
outputs go under `--out` (default: a new temp folder), with one log per check in `<out>/logs/`
and the table in `<out>/repro_report.md` / `.json`. Exit code 0 = no FAIL.

```bash
# from a fresh clone, venv active (Linux/macOS; PowerShell: same arguments)
python public/project/scripts/repro_check.py --out ../repro-out
# check another checkout (e.g. a clean worktree of the final commit) with this machine's venv
git worktree add --detach ../repro-wt <final commit>
python public/project/scripts/repro_check.py --repo ../repro-wt --out ../repro-out
git worktree remove --force ../repro-wt
```
Options: `--quick` (files + hygiene + self-tests only), `--skip-smoke` (no GPU benchmark),
`--device cpu|cuda|auto` for the tiny runs (default cpu, machine-independent), `--python`
(interpreter for the child checks, default the one running the script), `--timeout` per check,
`--clean` (delete `--out` afterwards).

| Row | What it checks | Fails when |
|---|---|---|
| `git` | commit, branch, clean/dirty (INFO) | never |
| `files:core` | 31 files stages 0–2 need (scripts, src packages, requirements, stage READMEs, the two stage-1 records used below) | any is missing |
| `files:later` | stage 3–5 files (shaping, generalization, analyze/figure/report/repro scripts, stage-2/3 records and reports, `reports/final/`) | never: MISS until the stage lands |
| `hygiene` | `public/project/`: API-key-like strings (FAIL), absolute `X:\Users` / `X:\courses` paths (WARN) | a key-like string |
| `smoke_test` | `smoke_test.py`: env steps and a finite DQN loss on cpu (+ GPU if present) | env failed or loss not finite |
| `selftest:*` | `baseline_ddqn.selftest`, `mario_common.selfcheck`, `shaping.selfcheck`, `ppo_sb3.selftest`, `generalization.selfcheck` (SKIP if a package is absent) | non-zero exit or a traceback |
| `baselines` | `eval_baselines.py --policy all --episodes 2 --seed 0` | not finished, or Always-Right no longer dies at x = 296 with return 231 |
| `floor-replay` | those 6 episodes vs the committed record `2026-11-19_baselines-1-1/s0` | any return / length / max_x / flag differs (the emulator is deterministic) |
| `ddqn-tiny` | the RUN.md §2 command (2 episodes, cap 300, burn-in 100) | not finished, ≠ 2 rows, or no loss logged |
| `ddqn-replay` | the RUN.md §2 CPU command vs the committed record `2026-11-19_smoke-run/stage1-smoke-cpu` | steps / return / length / max_x differ, or loss / Q / ε differ by > 1e-4 relative |
| `ddqn-stop` | a `STOP` file present at the start | status ≠ `stopped` or exit ≠ 0 |
| `ppo-tiny` | `train_ppo.py`, 1,024 steps, 2 subprocess envs, eval every 512 steps | not finished or no eval row |
| `analyze_runs` | `analyze_runs.py` over the two tiny runs | no `comparison.csv` |
| `make_figures` | `make_figures.py --help` (SKIP while the script does not exist) | non-zero exit |

Not covered (manual): fresh venv install (item 2), a full-budget run, the stage-3 shaped and
stage-4 1-2 runs at their real settings (their self-checks cover short forms of both), figure
diffs against the report (item 8, until `make_figures.py` has a check mode).

### Result on the committed code (2026-11-20, re-run 2026-11-21)
Run by Baruh's agent on Baruh's PC (GTX 1080, venv `mario-cu126`: torch 2.14.0+cu126), against a
**fresh detached git worktree of HEAD `0a9ef5d`** (branch `baruh/stages-0-1`, committed state
only; the worktree was removed afterwards), tiny runs on cpu. A long PPO main run was using the
GPU at the same time, so the timings are indicative only. **Overall PASS** (15 PASS, 1 MISS,
1 SKIP, 1 INFO; ≈ 3 min of child checks). The 2026-11-21 re-run on a new worktree of the same
HEAD gave the same table (OVERALL PASS, exit 0; `ppo_sb3` self-test 106 s with the GPU busy):

| Check | Status | Detail |
|---|---|---|
| git | INFO | `0a9ef5de0053`, clean |
| files:core | PASS | 31/31 |
| files:later | MISS | 11/20; missing: `make_figures.py`, `build_report.py`, `repro_check.py`, `experiments/` + `reports/stage-2-dqn-vs-ppo/`, `experiments/` + `reports/stage-3-reward-shaping/`, `reports/final/` (incl. `talk/slides.md`) — all stage-2/3/5 work not committed yet, expected |
| hygiene | PASS | no key-like strings, no absolute user paths in `public/project/` |
| smoke_test | PASS | env 1-1 steps, loss finite on cpu and cuda |
| selftest:baseline_ddqn / mario_common / shaping / ppo_sb3 / generalization | PASS ×5 | 4–21 s each |
| baselines | PASS | Always-Right max_x 296, return 231 |
| floor-replay | PASS | all 6 episodes identical to `2026-11-19_baselines-1-1/s0` |
| ddqn-tiny | PASS | 2 episodes, 413 steps, losses logged |
| ddqn-replay | PASS | identical to `stage1-smoke-cpu` (return 576.0, max_x 636, loss 3.25095) |
| ddqn-stop | PASS | status `stopped`, exit 0 |
| ppo-tiny | PASS | finished, 2 eval rows |
| analyze_runs | PASS | `comparison.csv` over both tiny runs |
| make_figures | SKIP | not in the commit |

So the committed stage 0–4 code reproduces from a clean checkout on this machine, and the
summaries record the right commit from a worktree (`summary.json` → `git.commit` = `0a9ef5d…`,
read from the worktree's `.git` file). Still open for the exit criterion: the same check **on a
machine that did not produce the runs** (e.g. Alon's node or Michelle's PC, with its own fresh
venv), and on the final commit once stages 2–5 are committed.

A `--quick` run on the uncommitted working tree the same day (not a clean-clone result): every
self-test PASS, `make_figures --help` PASS, and one hygiene WARN — the docstring of the new
`make_figures.py` (line 5) shows an absolute `A:/courses/...` `--runs-root` example; replace it
with a relative placeholder before committing. Fixed 2026-11-21 (now `--runs-root <runs folder
outside the repo, e.g. ../runs>`).

## Draft status (2026-11-22)
- Sections 05 Results, 06 Discussion and 07 Conclusion were rewritten on the final **preliminary**
  data: 3 DDQN + 3 PPO seeds (stage-2 record `2026-11-21_main-gtx1080-prelim`), PPO in both eval
  modes, and stage 4 on the final checkpoints (record `2026-11-21_main-prelim`). Each number has a
  `<!-- src: -->` comment. Word counts (whitespace tokens, excluding comments, including tables): 05 ≈ 1,450,
  06 ≈ 975, 07 ≈ 265.
- Figures were regenerated with `make_figures.py --runs-root <runs>`. The curves include all 6 main runs.
  The new `fig_generalization` (1-1 vs 1-2 grouped bars for DDQN final, PPO deterministic,
  PPO sampled, random and always-right, error bars = std over seeds) is drawn from the stage-4
  record's `eval_levels.csv` and checked against its `summary.json`. The eval-curve random reference
  is now the 30-episode value (844.6), not the 10-episode evaluator check (828.7).
- Build (Word COM): body 18 pages (guideline 8–20). The remaining `[[TBD]]` markers are team
  decisions 1–9, the stage-3 main runs and tuning, the title-page IDs, and sections 01/03/04.
- **Coherence pass (2026-11-22, later the same day).** All seven sections were read as one draft:
  - 01 Overview now gives the stage-2 and stage-4 headline results and the random reference
    844.6 → 648.2 (30 episodes; the old 828.7 → 652.1 was the 10-episode tooling check). It also
    defines "stages" and the numbered stage-2 "decisions" once, so later sections can name them.
  - Duplication removed: the shaped-seed collapse is told in 05 only (03 points to it), the
    bootstrap definition lives in 04 (05 points to it), and 06 refers to the PPO stability numbers
    in 05 instead of repeating them. The stall cost reads "up to about −780" (full clock-out, 03)
    vs "about −700" (clock-out at the first pipe, 05), two different scenarios from the stage-3 sources.
  - 04 now uses all six main runs for compute (DDQN 77.1–80.2 steps/s, 3.6–3.7 h) and describes the
    30-episode final-checkpoint evaluation with PPO in both modes, instead of the pilot number.
  - Checks: no hand-written section numbers (the build numbers headings); all cross-references
    resolve; 3 figures and 7 tables, each referenced in the text; 37 references cited = 37 in
    `references.md` = 37 in `references.bib`; build warnings: none.
  - Build (Word COM, also exported to PDF): **body 18 pages** (pages 2–19), 23 pages in total;
    5,750 body words. LibreOffice is not installed on this PC, so the count is Word's.
  - `talk/slides.md` numbers aligned with sections 05–07 (slides 5–9, 11, 13, 14, B2, B4, B5);
    the remaining slide TBDs are team decisions, stage 3, tuning, clips, the talk date and the commit.
- Still to do: team approval of stage-2 decisions 1–9 (or reruns), stage-3 main runs and the
  tuning grid (about 1–2 pages of room left under the 20-page limit), title-page IDs, final commit.
  The stage-2 records hold only `eval.csv`/`summary.json`, so the training curves and PPO stability
  numbers come from the raw run folders (exit criterion: figures from `public/experiments/`).

## 🔒 `public/submissions/` is locked
Only the final report and slide deck go to `public/submissions/`, and only through a PR approved
by **Baruh or Michelle**. Agents ask before **every** write there, even a typo fix
([conventions.md](../../docs/agent-instructions/conventions.md),
[compute.md](../../docs/agent-instructions/compute.md)). All drafts live in
`public/reports/final/` until then.

## Open items
- Deadline not published yet ([project-background.md](../../docs/agent-instructions/project-background.md)).
- Section authors not assigned (roles are "proposed, not final").
- Report template (Word / Google Docs / LaTeX) not chosen; whichever it is must enforce Arial 12,
  1.5 spacing, 1-inch margins.
