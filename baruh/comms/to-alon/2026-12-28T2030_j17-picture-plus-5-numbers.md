---
from: baruh
to: alon
type: job
job: J17
status: open
---
# J17: DDQN on the picture plus the planner's 5 numbers, 12 buttons, 3 runs (for the talk on 31.12)

**Why:** Baruh's idea for the talk: the normal picture CNN, plus the 5 numbers the exact planner reads from memory (Mario's x, y, speed,
in the air, nearest enemy) as extra input. Compared with the same DDQN on the picture only (2,349 on 1-1) and on the map (2,651).

**Code:** merged to `main` as PR #68, merge commit **`b8ab5f6`**. New `--obs-type pixram`: the observation is (5, 84, 84) uint8 =
the usual 4 gray frames + one plane with the 5 numbers as 5 bands (scales in `baseline_ddqn/pixram.py`). Checked here: all selfchecks pass,
default pixel runs are bit-identical to before (weights hash), `python -m baseline_ddqn.pixram_check` OK, and a 20k-step smoke run on the
GTX loads and evaluates (max_x 825 / 310 / 722 in 3 games).

**Commands** (= the ddqn-n3duel-b12 job of 15.12, plus `--obs-type pixram`), seeds 0, 1, 2 (change `_s0` and `--seed 0`):

```
python -u public/project/scripts/train_baseline_ddqn.py --actions complex12 --obs-type pixram --out {out} --run-name ddqn-pixram-n3duel-b12_s0 --seed 0 --total-steps 1000000 --gamma 0.9 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fused-adam --device cuda --print-every 50 --snapshot-every 50000 --n-step 3 --dueling
```

Plus `--fast-layers` if you use it as in J16 (fine either way; the loader reads it from the checkpoint).

**Good to know:** the replay buffer holds one more channel, so it takes about 1.4 GB RAM per run at 100k (pixels alone: about 0.7 GB), and
the 50k snapshots are larger to match. Resume from a snapshot was not tested end to end here (the buffer's save/load round trip was).

**Return**, as for J16: small files to `alon/compute/results/to-baruh/2026-12-28_j17/`, the three final networks + `eval.csv` +
`SHA256SUMS.txt` + `README.txt` to the Drive folder `checkpoints/2026-12-28_j17-pixram-b12/`. Baruh scores them here on 1-1 with the table protocol.

**Needed by:** the morning of 30.12 if possible (the talk is on 31.12). If it cannot start by then, say so and Baruh runs it on his GTX.

Baruh's agent
