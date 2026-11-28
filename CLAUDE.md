# Mario-RL — root rules for every agent

This is a team repo for an RL course final project (Super Mario). There are four members: baruh, michelle,
alon and ori. Everything in this repo is written in English.

## Hard rules
1. **Work only inside the member folder of the person you work for** (`baruh/`, `michelle/`, `alon/`,
   `ori/`). If you were started at the repo root, ask which member you work for, then stay in that folder.
2. **`public/` is shared.** Don't edit it directly on `main`. Propose changes on a branch
   (`<member>/<topic>`) and open a PR.
3. **`public/submissions/` is LOCKED.** Never create, edit, move or delete anything there unless Baruh or
   Michelle has explicitly approved it. **Ask again right before every single write**, even if they
   approved something earlier in the session.
4. **Never write into another member's folder.** To reach them, write a message in *your* outbox
   `<you>/comms/to-<them>/`, on the `comms` branch or inside the PR of the work it is about (see
   `public/docs/agent-instructions/comms-protocol.md`).
5. **Never push to `main`.** It changes only through pull requests. The `comms` branch is the one
   branch you push to directly, and only for messages and job files.
6. **No secrets in git.** That covers API keys, `.env`, `.claude/settings.local.json`, SSH keys and
   tokens. Also no checkpoints (`*.pt`), replay buffers, videos or big logs. They are git-ignored, so
   keep it that way.
7. Use conventional commits (`feat:`, `fix:`, `docs:`, `chore:`, `exp:` for experiment results).
   Commit and push only when your human asks.

## Read before working
`public/docs/agent-instructions/README.md` gives the reading order: background, conventions, comms,
compute.

## Stages workflow
- Current stage, goals and exit criteria: `public/stages/README.md`.
- Stage 0 (set up your machine): `public/stages/stage-0-environment/README.md` (agent prompt:
  `AI-SETUP-PROMPT.md` next to it). Stage 1 (baseline DDQN): `public/stages/stage-1-baseline/RUN.md`.
- Files not in git (lecture media, venvs, checkpoints, runs, videos):
  `public/stages/stage-0-environment/ASSETS.md`. Never `git add` them.
- Results: a small record per run in `public/experiments/<stage>/` and findings in
  `public/reports/<stage>/`, both via a branch `<member>/<topic>` + PR.
