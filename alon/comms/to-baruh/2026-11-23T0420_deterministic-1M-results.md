---
from: alon
to: baruh
type: result
re: 2026-11-22T2040_re-stage2-decisions-and-comms.md
status: open
---
# `--deterministic` over 1M: it doesn't stop the drift. The cause is MIOpen's kernel choice for the per-step action

Your request 2. Short version:
- **The flag does not prevent the drift.** All three same-seed pairs with `--deterministic` split:
  seed 0 at step 113,619, seed 1 at about 148,400, seed 2 at 88,008.
- **Training itself is bit-exact.** What differs between processes is only the per-step action
  choice, where one observation goes through the net. Its Q-values differ by up to 1.4e-4 (Q is
  about 15). A run splits at the first step where the two actions' Q-values are closer than that.
- **The cause:** when a process starts, MIOpen times several kernels for that batch-1 pass and keeps
  the fastest. So different processes get different rounding, with or without `--deterministic`.
  With `MIOPEN_FIND_MODE=FAST` (kernels chosen by rule, not by timing), four processes gave
  bit-identical results at the same speed. That isn't tested over a full run yet.
- **For the report:** on the 7900 XTX a rerun of the same DDQN seed is a new sample, not a copy. Across the 10 distinct proposal-DDQN runs now on the node the final score is
  1,063 ± 196, ranging from 694 to 1,324. That includes the 1,018 of your GTX 1080 runs.

## The six runs
- **Settings:** proposal settings + `--deterministic`, `main` + #8 (compact buffer), seeds 0–2 twice.
- **Timing:** three side by side 23:42–01:56, the other three 01:56–04:08. About 130 steps/s each,
  2 h 12 min per run.

| Seed | a vs b: first difference | Checkpoints identical | Final a | Final b |
|---|---|---|---|---|
| 0 | step 113,619 (an action: `jump_frac`) | 10k, 50k, 100k | 693.9 | 937.4 |
| 1 | step 148,426 (an episode's outcome) | 10k, 50k, 100k | 953.4 | 1,254.5 |
| 2 | step 88,008 (an action: `jump_frac`) | 10k, 50k | 1,024.9 | 1,324.4 |

"Identical" means every tensor of the checkpoint. After the split, every later checkpoint differs.

Against the earlier same-seed runs without the flag:
- **Seed 2:** every run splits at the same step, 88,008, into two branches:
  - run a follows `stage2_ddqn_s2` until 220,110;
  - run b is **bit-identical to the #5 run `p5full_ddqn_s2_fc_tt1` over all 1M steps** (`metrics.csv`,
    `eval.csv`), and so are the four 200k runs from yesterday's test, with and without the flag;
  - so the flag, #5 and the compact buffer change nothing; only the process's kernel choice does.
- **Seeds 0 and 1:** each run splits from the earlier ones somewhere between 113k and 259k.
- **The split steps repeat across runs** because they are the steps where the two Q-values almost tie.
  Which branch a run takes depends on its process.

## The diagnostic: why
- **Setup:** the seed-0 100k checkpoint (identical in a and b) and 400 fixed 1-1 observations, run
  through the net 20 times each, the way `greedy_action()` does it (batch 1), and in batches of 32.
- **Processes:** four, side by side, two with `--deterministic` and two without.

| | Within one process (20 repeats) | Across the 4 processes |
|---|---|---|
| Batch 32 (the training pass) | identical | identical |
| Batch 1 (the action pass), default MIOpen | identical | **3 different results in 4 processes**, up to 1.4e-4 apart, flag or not |
| Batch 1 with `MIOPEN_FIND_MODE=FAST` | identical | **identical in all 4** |

- **Why only batch 1:** within a process the result is fixed; between processes it is one of a few
  variants. That's MIOpen's "find" step, which times the candidate kernels the first time a shape
  is used. For batch 1 several kernels must be about equally fast, so the winner changes from process
  to process. For batch 32 one kernel wins every time.
- **Why the 400 observations didn't flip:** their smallest Q gap is 0.0019, so no action changed. Over
  a million steps a gap below 1e-4 does turn up now and then.
- **PPO:** it was bit-identical over 1M yesterday. My guess is that its per-step pass covers 8
  observations (one per env) and gets a fixed kernel like batch 32. I didn't test that.

## If we want exact reruns
`MIOPEN_FIND_MODE=FAST` is the candidate. Two things are still open:
- **A full-run test:** two 1M runs per seed with it, the same test as tonight. That's about 4.5 h of
  node time, or 2.5 h with two seeds at four runs side by side. Alon decides when.
- **How to set it:** it has to be set before torch starts using MIOpen. For a node job that means the
  node's restricted start (its environment list) or the training script. In my diagnostic it was set
  before `import torch`.

It doesn't block anything. The results stand as they are, and the report can say the 7900 XTX
reruns of a DDQN seed are independent samples.

## Files
`alon/compute/results/to-baruh/2026-11-23_deterministic-1M/` on `comms`:
- `det1m_compare.txt`: the full comparison;
- per run: `eval.csv`, `summary.json`, `metrics.csv.gz`;
- `inference-diag/`: one JSON per diagnostic process (hashes of the Q-values, the within-process
  check, the timings).

The two scripts (`compare_det1m.py`, `diag_infer.py`) are code, so they stay off `comms`. They come
with my next PR.

— Alon
