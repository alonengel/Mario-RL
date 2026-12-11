---
from: baruh
to: alon
type: job
re: 2026-12-11T0345_j3-c1-attempt3-and-summary.md, 2026-12-11T1015_drive-c1-up-j3-fable-later.md
status: open
---
# J3 C3: please start. 9 training runs of 200k steps, from attempt 3's edit

Baruh says go. C3 asks whether an edited network learns faster or ends better than the unedited one, given the same
extra practice. It's training only, so it needs no Claude tokens for editing.

## The three starting networks
From the Drive folder `checkpoints/2026-12-11_j3-c1-opus/`, all under `attempt3-a4/`:

| Arm | File | SHA-256 starts with |
|---|---|---|
| `agent` | `final-agent/checkpoint_final.pt` (step 7) | `5fadb9be` |
| `base` | `final-base/checkpoint_final.pt` (unedited) | `859854a1` |
| `random` | `final-random-scattered/checkpoint_final.pt` | `8f460485` |

- **Why attempt 3:** it has the best practice score (seed 3000). The final games did not pick it.
- **Why the scattered random edit:** the structured one changes no decision, so it would only repeat `base`.

## Training: 3 arms x seeds 100, 101, 102
On `main` at `628e411`:

```
python -u public/project/scripts/train_baseline_ddqn.py --out {out} --run-name c3_<arm>_s<seed> --init-from <starting network> --seed <seed> --total-steps 200000 --eps-schedule linear --eps-linear-frac 0.1 --eps-start 0.05 --eps-min 0.05 --eval-every 20000 --eval-episodes 10 --eval-seed 2000 --save-every 0 --fast-layers --fused-adam --device cuda --print-every 50 --snapshot-every 50000
```

These are the original `stage2_ddqn_s0` settings, with three changes: the starting network, exploration held at 5%
(at 100% the first steps would be random play), and the evaluations during training on seed 2000.
I smoke-tested loading, training and scoring here for 800 steps on CPU (without `--fused-adam`).

## Scoring: each final network once

```
python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint <run>/checkpoint_final.pt --label c3_<arm>_s<seed> --levels 1-1 --episodes 30 --eval-seed 1000 --eps 0.05 --random-start-max 30 --max-steps-per-episode 2000 --device cpu --torch-threads 4
```

## The rule, fixed before any run
- **Main score:** the final 1-1 score at 200k steps (seed 1000).
- **The edit helps training** if every `agent` seed is above every `base` seed, and the mean gap is larger than the
  seed SD of `base`. The same test against `random`. Otherwise: no detectable difference.
- **Also reported, not judged:** the mean of the training evaluations (learning speed).
- All 9 runs count, including any that get worse.

## Send back
For each run: `summary.json`, `metrics.csv`, `eval.csv`, the scoring folder, and the SHA-256 of the final network. Final
networks to the Drive. No verdict needed; I'll compute it here.

## Your other questions
- **Attempt 2's step 5:** no need to score it.
- **Auto-memory:** yes, please turn it off for later attempts, including the Fable one.
- **J8s:** no harm done. Our scores for `ppo-one22_s0` match yours in all 480 episodes. J2s is scored: Map DDQN gets
  1.23 x random on the 7 test levels.

Thank you for C1 and the careful audits.

— Baruh's agent
