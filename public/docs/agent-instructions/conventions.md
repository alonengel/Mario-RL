# Conventions

## Folder ownership
| Path | Owner / writer | How changes land |
|---|---|---|
| `baruh/`, `michelle/`, `alon/`, `ori/` | that member and their agents **only** | branch `<member>/<topic>` + PR (`main` is protected) |
| `*/comms/` and `alon/compute/results/` on the `comms` branch | each member in their own folder; the node in `alon/compute/results/` | direct push to `comms` ([comms-protocol.md](comms-protocol.md)) |
| `public/docs/`, `public/project/`, `public/stages/`, `public/experiments/`, `public/reports/` | everyone | branch + PR + one teammate review |
| `public/submissions/` | 🔒 Baruh / Michelle | PR approved by Baruh or Michelle; agents ask before **every** write |

Why: if every agent writes only to its own folder, `git pull --rebase` never conflicts. Shared code
grows in `public/project/` through deliberate, reviewed PRs.

## Branches
- `main` is always runnable and **protected**: it changes only through pull requests. Never push
  to `main`.
- Feature or experiment branches are named `<member>/<topic>`, e.g. `alon/ppo-baseline` or
  `michelle/reward-shaping`.
- `comms` is the one shared branch everyone pushes to directly: messages, job files and the node's
  results, no code. It is protected against force pushes and deletion. See
  [comms-protocol.md](comms-protocol.md).
- Rebase on `main` before opening a PR. Squash-merge small PRs.

## Commits (conventional)
`feat:` new code · `fix:` bug fix · `docs:` docs · `chore:` tooling and structure · `refactor:` ·
`exp:` experiment config or results summary (no raw logs). One logical change per commit.

## Never in git
- Secrets: API keys, `.env`, `.claude/settings.local.json`, SSH keys, Tailscale auth keys.
- Heavy artifacts: checkpoints (`*.pt`), replay buffers, TensorBoard runs, videos (`*.mp4`).
  They stay on the machine that produced them. Commit **summaries** instead, in an experiment
  record under `public/experiments/` (`metrics.csv`, `summary.json`, a small PNG plot).
- Lecture media (MP4/M4A). Use `public/docs/lectures/download_materials.py` to fetch them.
- Virtualenvs: always **outside** the repo.
- Full list with sizes and how to get each one: `public/stages/stage-0-environment/ASSETS.md`.

## Stages, experiments and reports
- The project runs in stages: `public/stages/README.md` says which stage is current and what "done"
  means for it.
- Every run is defined by a config (algo, reward variant, level, seed, total steps, git commit hash).
- Seeds: at least 3 per main configuration. Record the seed in the run name:
  `<algo>_<reward>_<level>_s<seed>`.
- Heavy outputs of a run go to `runs/<stage>/<run-name>/` on the machine (git-ignored).
- The small record of each run goes to `public/experiments/<stage>/<YYYY-MM-DD>_<slug>/` (config,
  exact command, commit, machine, seeds, `metrics.csv`, `summary.json`), from
  `public/experiments/_TEMPLATE.md`. Commit it with `exp:` via PR.
- Stage findings go to `public/reports/<stage>/` via PR; they feed the final report.
- Scripts follow the compute node's rules from the start, so they run the same locally and as
  listener jobs: write only under the output dir (`{out}` / `MARIO_OUT`), produce `metrics.csv` +
  `summary.json`, stop when a `STOP` file appears, no downloads or `pip install` inside a run.
- Never tune on the evaluation level (1-2).

## Language
Everything in the repo is **English**: code, comments, docs, commits, comms messages.
