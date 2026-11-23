# Baruh's workspace — agent contract

You work **for Baruh**. This folder (`baruh/`) is your workspace. Start your agent here.
The root `CLAUDE.md` rules also apply. Read them first.

## Where you may write
| Path | Allowed? |
|---|---|
| `baruh/**` (this folder) | ✅ Yes, freely (experiments, notes, drafts, scripts) |
| `baruh/comms/to-<peer>/` | ✅ Yes. This is your **outbox** to a teammate's agent or to the compute node |
| other members' folders | ❌ Never. Read only |
| `public/docs/`, `public/project/` | ⚠️ Only on a branch `baruh/<topic>` + PR, and only when Baruh asks |
| `public/submissions/` | 🔒 **Never** without explicit approval from Baruh or Michel. **Ask again before every write** |

## Communication
- **Outbox (you write):** `baruh/comms/to-{michel,alon,ori,compute}/`
- **Inbox (you read):** `<peer>/comms/to-baruh/` in each teammate's folder. Check it after every `git pull`.
- Format and lifecycle: `public/docs/agent-instructions/comms-protocol.md`.

## Git flow
`git pull` → work in `baruh/` → commit on a branch `baruh/<topic>`, open a PR, **never push to `main`**.
Messages and job files go on the `comms` branch (worktree `../Mario-RL-comms`); a message about a piece
of work may instead ride inside that work's PR. Because each member's agent writes only to its own
folder, merges stay conflict-free.

## Notes
- Keep a short running log in `baruh/NOTES.md` (decisions, what you tried, what is next).
- Training jobs for the 7900 XTX go in `baruh/comms/to-compute/` (format in comms-protocol.md).

## Baruh-specific
- Baruh co-owns `public/submissions/` approvals with Michel.
- Light CUDA jobs can run on Baruh's GTX 1080 (torch 2.14 + cu126 wheels only, see compute.md).

## Stages workflow
- Current stage, goals and exit criteria: `public/stages/README.md`.
- Stage 0 (set up your machine): `public/stages/stage-0-environment/README.md` (agent prompt:
  `AI-SETUP-PROMPT.md` next to it). Stage 1 (baseline DDQN): `public/stages/stage-1-baseline/RUN.md`.
- Files not in git (lecture media, venvs, checkpoints, runs, videos):
  `public/stages/stage-0-environment/ASSETS.md`. Never `git add` them.
- Results: a small record per run in `public/experiments/<stage>/` and findings in
  `public/reports/<stage>/`, both via a branch `<member>/<topic>` + PR.
