# Conventions

## Folder ownership
| Path | Owner / writer | How changes land |
|---|---|---|
| `baruh/`, `michel/`, `alon/`, `ori/` | that member and their agents **only** | direct push is fine if only your folder changed |
| `public/docs/`, `public/project/` | everyone | branch + PR + one teammate review |
| `public/submissions/` | 🔒 Baruh / Michel | PR approved by Baruh or Michel; agents ask before **every** write |

Why: if every agent writes only to its own folder, `git pull --rebase` never conflicts. Shared code
grows in `public/project/` through deliberate, reviewed PRs.

## Branches
- `main` is always runnable.
- Feature or experiment branches are named `<member>/<topic>`, e.g. `alon/ppo-baseline` or
  `michel/reward-shaping`.
- Rebase on `main` before opening a PR. Squash-merge small PRs.

## Commits (conventional)
`feat:` new code · `fix:` bug fix · `docs:` docs · `chore:` tooling and structure · `refactor:` ·
`exp:` experiment config or results summary (no raw logs). One logical change per commit.

## Never in git
- Secrets: API keys, `.env`, `.claude/settings.local.json`, SSH keys, Tailscale auth keys.
- Heavy artifacts: checkpoints (`*.pt`), replay buffers, TensorBoard runs, videos (`*.mp4`).
  They stay on the machine that produced them. Commit **summaries** instead: a CSV of metrics, a
  small PNG plot, a 1-paragraph `RESULTS.md`.
- Lecture media (MP4/M4A). Use `public/docs/lectures/download_materials.py` to fetch them.

## Experiments
- Every run is defined by a config (algo, reward variant, level, seed, total steps, git commit hash).
- Seeds: at least 3 per main configuration. Record the seed in the run name:
  `<algo>_<reward>_<level>_s<seed>`.
- Never tune on the evaluation level (1-2).

## Language
Everything in the repo is **English**: code, comments, docs, commits, comms messages.
