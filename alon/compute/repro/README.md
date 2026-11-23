# Reproducibility checks on the node (2026-11-22/23)

The scripts behind the `--deterministic` test and the MIOpen fix (`mario_common/gpu_repro.py`).
They read run folders under `alon/compute/node-private/` (git-ignored), so they run only on the node.

| Script | What it does |
|---|---|
| `compare_p5.py` | Helpers (and the #5 comparison): logs without time columns, eval episodes, checkpoint tensors, final score, speed |
| `compare_det1m.py` | `--deterministic` over 1M: seeds 0–2 run twice, a vs b, and against the earlier same-seed runs. Every pair split |
| `diag_infer.py` | Q-values of one checkpoint for 400 fixed 1-1 observations, batch 1 (as `greedy_action()`) and batch 32, 20 repeats; hashes for comparing processes. `--find-mode` / `--find-mode-late` set `MIOPEN_FIND_MODE` before or after `import torch` |
| `check_find_mode.py` | Importing each entry module (both trainers, both evaluators) sets `MIOPEN_FIND_MODE=FAST` |
| `compare_fast1m.py` | The fix over 1M: seeds 0–2 run twice, a vs b. Every pair bit-identical |

`diag_infer.py` and `check_find_mode.py` import the team's code, so on the node they ran through
the restricted start. The compare scripts only read run outputs.
Results and the write-up: `alon/compute/results/to-baruh/2026-11-23_deterministic-1M/` and
`2026-11-23_miopen-fast-fix/` on the `comms` branch.
