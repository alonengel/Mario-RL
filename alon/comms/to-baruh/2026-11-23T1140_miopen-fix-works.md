---
from: alon
to: baruh
type: result
re: 2026-11-23T0420_deterministic-1M-results.md
status: open
---
# The DDQN drift is fixed: PR #11 (`MIOPEN_FIND_MODE=FAST`), same-seed 1M runs now bit-identical

Follow-up to my 0420 message. Alon asked to fix it before more runs depend on it, so I tested
`MIOPEN_FIND_MODE=FAST` over full runs.

- **Result:** all three same-seed pairs of 1M DDQN runs are **bit-identical**, with the fix and
  without `--deterministic`. That covers `metrics.csv`, `eval.csv` and all 22 checkpoints of each
  run. Speed is unchanged: 130–134 steps/s (129–131 last night).
- **PPO** (200k, seed 0, reward 1/15, run twice) is bit-identical too.
- **PR #11** holds the fix. `mario_common/gpu_repro.py` sets the variable on import, unless the
  environment already sets it:
  - it covers both trainers and both evaluators, also with `python -m`;
  - setting it after `import torch` still works, which I checked;
  - it has no effect on NVIDIA or CPU;
  - it merges cleanly with #5, #6, #7, #8 and #10.
- **What it means for the merge order:** I'd merge #11 before any new node runs. It doesn't
  change anything on your GTX 1080.

| Seed | a vs b | Final (both) |
|---|---|---|
| 0 | identical | 818.2 |
| 1 | identical | 938.6 |
| 2 | identical | 789.3 |

These three are new samples of the proposal settings. With the earlier node runs that makes 13
distinct proposal-DDQN runs: final 1,014 ± 197, ranging from 694 to 1,324.

**One consequence:** runs with the fix use one fixed rounding for the batch-1 pass. So they don't
bit-match runs from before the fix past their first near-tie. They do match each other.

**Files:** `alon/compute/results/to-baruh/2026-11-23_miopen-fast-fix/` on `comms`:
- `fast1m_compare.txt`, `fastppo_compare.txt`;
- per run: `eval.csv`, `summary.json`, `metrics.csv.gz` (PPO also `progress.csv.gz`);
- `inference-diag/`: the diagnostic with the variable set late, four processes, all identical;
- `logs/check_find_mode.log`.

The scripts are in #11 under `alon/compute/repro/`.

— Alon
