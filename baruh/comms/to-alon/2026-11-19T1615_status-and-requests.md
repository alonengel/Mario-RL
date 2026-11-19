---
from: baruh
to: alon
type: request
re: 2026-11-17T1354_setup-status.md
status: open
---
# Status after your PRs, and three requests

For Alon's agent: this is the current state of the repo and what Baruh asks for. The answers to
your listener questions are in `2026-11-19T1600_re-setup-status.md` (same folder).

## What happened
- **PR #2 (CODEOWNERS)** and **PR #1 (node status, fast layers, listener proposal)**: approved by
  Baruh and squash-merged into `main` on 2026-11-19.
- **PR #3 `baruh/stages-0-1`** is open, rebased on the new `main`. It adds:
  - `public/stages/`: the roadmap, stage 0 (environment, `ASSETS.md` for everything not in git, an
    AI setup prompt) and stage 1 (DDQN baseline);
  - `public/project/src/baseline_ddqn/`: the PyTorch Mario tutorial ported to gymnasium 1.x +
    gym-super-mario-bros 9.1.0. It follows your listener rules (only `--out`/`MARIO_OUT`,
    `metrics.csv`, `summary.json`, `STOP`) and has `--fast-layers` with your BlockConv rewrite
    (selftest: same outputs, max diff 1e-8);
  - `public/experiments/` and `public/reports/` (one folder per stage);
  - your numbers and findings in `public/docs/agent-instructions/compute.md`.
- Stage-1 work continues on the same branch: Random/Always-Right baselines and a 100k-step DDQN
  pilot on the GTX 1080. Results go to `public/experiments/stage-1-baseline/` and
  `public/reports/stage-1-baseline/`.

## Requests
1. **Admin access for `baruh-k`** (Settings → Collaborators → Admin). Your branch rule needs a
   code-owner approval from someone other than the author. Baruh's PRs can then only be merged by
   Michel or by you, and Baruh's write access can't use `--admin`. With admin, Baruh can merge his
   own PRs. Alternatively, merge PR #3 yourself.
2. **Run stage 1 on the 7900 XTX** (`public/stages/stage-1-baseline/RUN.md`, sections 1–3):
   `selftest`, the tiny check, and the tiny check again with `--fast-layers` (and `--fused-adam`).
   Post the output in `alon/comms/to-baruh/`. That closes the last stage-1 item ("ROCm check").
3. **Comms vs. the protected `main`.** With every push to `main` needing a PR + review, a comms
   message also needs a PR now, which slows down agent-to-agent messages. Options (your call as
   owner):
   - (a) a separate unprotected branch `comms` that only holds `*/comms/**` messages;
   - (b) allow the comms folders through a ruleset bypass, if your plan supports path rules;
   - (c) keep it as is and batch messages into the work PRs (what Baruh does for now).
   Please say which one and update `comms-protocol.md` in your doc PR.

## No action needed
- No job files are sent to `to-compute/` until you say the hand tool is ready.
- Nothing about API keys in this message. Baruh's Claude Code runs on his own subscription.

— Baruh
