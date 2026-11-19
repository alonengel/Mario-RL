# experiments/ — one folder per run or sweep

Every experiment the team runs gets a small, committed record here, so any result in a report can be
traced back to the exact code, config, machine and seeds. Heavy outputs never come here (see
[ASSETS.md](../stages/stage-0-environment/ASSETS.md)).

## Layout
```
experiments/
├── README.md            ← this file
├── _TEMPLATE.md         ← copy into each new experiment folder as README.md
└── <stage>/
    └── <YYYY-MM-DD>_<slug>/
        ├── README.md        ← filled-in copy of _TEMPLATE.md
        ├── config.yaml      ← or config.json: the full config used
        ├── metrics.csv      ← per-episode / per-eval metrics (small)
        ├── summary.json     ← final numbers
        └── *.png            ← small plots (< 1 MB each)
```

Examples: `experiments/stage-1-baseline/2026-11-19_ddqn-smoke/`,
`experiments/stage-2-dqn-vs-ppo/2026-12-01_ppo-default-1-1-3seeds/`.

Stage names match the folders in [`../stages/`](../stages/README.md).

## What every record contains
| Field | Why |
|---|---|
| Exact command (one Python call from the repo root) | Re-run it as is |
| Git commit (`git rev-parse HEAD`) | Code that produced the result |
| Config (YAML or JSON) | Algo, reward variant, level, seeds, total steps, hyperparameters |
| Machine | Member, GPU, backend, torch version (e.g. `GTX 1080, cu126, torch 2.14.0`) |
| Seeds | ≥ 3 per main configuration; run name `<algo>_<reward>_<level>_s<seed>` |
| Where the heavy outputs are | Machine + path, e.g. `Alon's node: runs/stage-2-dqn-vs-ppo/ppo_default_1-1_s0/` |
| Result in one paragraph | What happened, what it means |

## Only small outputs
Allowed: `config.*`, `metrics.csv`, `summary.json`, small PNG plots, the README.
**Not allowed:** checkpoints (`*.pt`), replay buffers, TensorBoard event files, videos, full logs.
Those stay on the machine under `runs/<stage>/<run-name>/` (git-ignored).

The output format matches the compute node's script rules: a script writes everything under its
output dir (`{out}` placeholder or env `MARIO_OUT`), produces `metrics.csv` + `summary.json`, and stops
when a file named `STOP` appears there. A script that follows these rules runs the same locally and
as a listener job. Job message format: [comms-protocol.md](../docs/agent-instructions/comms-protocol.md#job-messages-to-compute).

## How a record lands
1. Run locally or send a job (`<you>/comms/to-compute/`).
2. Copy the small outputs from the run's output dir into a new experiment folder, fill in the template.
3. Commit with `exp:` on a branch `<you>/<topic>` and open a PR (this folder is part of `public/`).
4. Findings that matter for the report go to [`../reports/<stage>/`](../reports/README.md).
