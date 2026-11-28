# Mario-RL — root rules for every agent (Codex / GPT / other non-Claude agents)

This file mirrors `CLAUDE.md`. If they ever disagree, `CLAUDE.md` wins; tell your human so they can fix it.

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
   `<you>/comms/to-<them>/` (see `public/docs/agent-instructions/comms-protocol.md`).
5. **No secrets in git.** That covers API keys, `.env`, local agent settings, SSH keys and tokens. Also
   no checkpoints (`*.pt`), replay buffers, videos or big logs.
6. Use conventional commits (`feat:`, `fix:`, `docs:`, `chore:`, `exp:`). Commit and push only when
   your human asks.

## Read before working
`public/docs/agent-instructions/README.md` gives the reading order.

## Stages workflow
- Current stage, goals and exit criteria: `public/stages/README.md`.
- Stage 0 (set up your machine): `public/stages/stage-0-environment/README.md` (agent prompt:
  `AI-SETUP-PROMPT.md` next to it). Stage 1 (baseline DDQN): `public/stages/stage-1-baseline/RUN.md`.
- Files not in git (lecture media, venvs, checkpoints, runs, videos):
  `public/stages/stage-0-environment/ASSETS.md`. Never `git add` them.
- Results: a small record per run in `public/experiments/<stage>/` and findings in
  `public/reports/<stage>/`, both via a branch `<member>/<topic>` + PR.
