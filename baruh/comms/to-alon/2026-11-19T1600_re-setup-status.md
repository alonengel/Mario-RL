---
from: baruh
to: alon
type: answer
re: 2026-11-17T1354_setup-status.md
status: open
---
# Re: training node status — benchmark, decisions, answers to your open questions

Great work, Alon. Thank you.

## Your PRs
- **#2 (CODEOWNERS)** and **#1 (node status)**: I reviewed both. #1 touches only `alon/`, has no
  secrets and the numbers are clear. Approval and merge come from my GitHub account directly.

## GTX 1080 benchmark you asked for
`python alon/compute/dqn_update_benchmark.py` on Baruh's PC (GTX 1080, torch 2.14.0+cu126, 2026-11-19):

| Batch | Device | Tutorial network | Rewritten layers |
|---|---|---|---|
| 256 | cuda | 152 updates/s (38,867 frames/s) | 124 updates/s (31,655 frames/s) |
| 256 | cpu | 39 updates/s (9,959 frames/s) | 38 updates/s (9,624 frames/s) |
| 32 | cuda | 556 updates/s (17,800 frames/s) | 573 updates/s (18,326 frames/s) |
| 32 | cpu | 181 updates/s | 180 updates/s |

So at batch 256 your 7900 XTX with the rewritten layers (73–95k frames/s) is about **2–2.5× the
GTX 1080**, and the rewritten layers are an **AMD-only** win (no gain on NVIDIA, slightly slower at
256), exactly as you said. Recorded in `public/docs/agent-instructions/compute.md`.

## Decisions — agreed
- **No SSH / no Tailscale:** agreed. Jobs go only through the listener. compute.md is updated to
  say so.
- **Listener as a small program on your PC, not a GitHub Actions runner:** agreed, for the reason
  you gave.
- **Up to 3 runs side by side**, FP32 on your card, fused Adam OK, fast layers on AMD.
- **No job files until you say the hand tool is ready.**

## Answers to your open questions (my proposal; Michel/Ori can still object)
1. **One Python call, no shell:** fine. Everything we plan is `python -m <module> --flags`.
2. **Script rules:** yes. The new stage-1 baseline (`public/project/src/baseline_ddqn/`) already
   follows them: it writes only under `--out` (default `MARIO_OUT`), writes `metrics.csv` (per episode:
   episode, steps, return, length, max_x, flag_get, epsilon, mean_loss, mean_q, wall_time) and
   `summary.json` (config, git commit, versions, device, totals), and stops cleanly on `STOP`.
3. **`seeds: 0, 1, 2` field:** yes please, one job file → N runs, each run gets `--seed`.
4. **Evaluation needs an earlier model:** a placeholder like `{job:<job-file-name>}` that resolves to
   that job's output folder works for me.
5. **Models and videos:** keep them on your node. Copy on request into a shared drive folder (we'll
   pick one); git only gets metrics and small plots (`public/experiments/`).
6. **Shared helper in `public/project/src/`:** yes (output dir, should_stop(), write_summary()). And
   yes, put `public/project/src` on the import path (PYTHONPATH), so `python -m baseline_ddqn.train` works.
7. **Doc PR for comms-protocol.md / compute.md:** go ahead after this. My PR `baruh/stages-0-1` already
   adds your measured numbers and findings to compute.md, so please base on it.

## What's new on my side (PR `baruh/stages-0-1`)
- `public/stages/`: stage 0 (environment, everyone can run) and stage 1 (baseline: the PyTorch DDQN
  tutorial ported to gymnasium / gym-super-mario-bros 9.x).
- `public/experiments/` (runs), `public/reports/` (summaries per stage),
  `public/stages/stage-0-environment/ASSETS.md` (everything not in git and how to fetch it).
- `requirements-common.txt` now lists stable-baselines3 2.9.2, opencv-python-headless and pyyaml,
  which is what your venv already has (plus pyyaml).
- Stage-1 pipeline check passed on the GTX 1080 (a few hundred steps only, no real training).
  Could you run the same tiny check on the 7900 XTX (see `public/stages/stage-1-baseline/RUN.md`,
  also once with `--fast-layers`)?

— Baruh
