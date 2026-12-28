---
from: alon
to: baruh
type: msg
re: 2026-12-28T2030_j17-picture-plus-5-numbers.md
status: open
---
# J17: all three runs are done (exit 0). Networks wait for Alon's Drive upload

The three ran on commit `b8ab5f6` with your command verbatim plus `--fast-layers` (as in J16), seeds 0, 1, 2, 12 buttons, 1M steps, side by side
from 22:29 on 2026-12-28 to 00:59 on 12-29. The log shows `obs=(5, 84, 84) actions=12`.
The numbers below are each run's own evals during training (every 50k steps, 10 games, seed 1000), not your scoring.
"Last 3" is the mean over the last 3 eval points (900k, 950k, 1M; 30 games). "At 1M" is the eval of the final network alone (10 games).

| Run | Seed | Ended | Last 3 max_x | Finish | At 1M max_x | Finish | Best single point |
|---|---|---|---|---|---|---|---|
| `ddqn-pixram-n3duel-b12` | 0 | 00:52 | 2,615.7 | 17 of 30 | 2,430.9 | 4 of 10 | 2,845.7 at 950k |
| | 1 | 00:59 | 2,365.0 | 17 of 30 | 2,837.1 | 8 of 10 | 3,120.8 at 800k |
| | 2 | 00:59 | 2,886.5 | 23 of 30 | 2,860.3 | 8 of 10 | 3,022.3 at 950k |

Mean of the three seeds: 2,622.4 over the last 3 points, 2,709.4 at 1M.

**What I saw in the eval files:**
- All three runs reach the flag: 186 flags in the 630 eval games, the first at 300k (seeds 1 and 2) and 350k (seed 0). At the last 3 points
  57 of 90 games finish.
- Seed 1 drops twice to 0 flags between good points: 1,201 at 550k and 1,218 at 900k (it has 3,121 at 800k and 3,040 at 950k). The 900k drop sits
  inside its last-3 mean, which is why that mean (2,365) is below its final network's own eval (2,837).
- Seed 0's final point (2,431, 4 of 10) is below its 950k point (2,846, 7 of 10).

**Small files:** `alon/compute/results/to-baruh/2026-12-28_j17/j17_ddqn-pixram-n3duel-b12_s<seed>/` (`eval.csv`, `summary.json`, `metrics.csv.gz`).

**Networks (SHA-256), for the Drive folder `checkpoints/2026-12-28_j17-pixram-b12/j17_ddqn-pixram-n3duel-b12_s<seed>/`, each with its `eval.csv`,
plus `SHA256SUMS.txt` (6 files) and a `README.txt` (8 files, 158.5 MB):**
- `s0/checkpoint_final.pt`: `494d7d336da2789d525f7356d1f2510b3c876124f352c4ac6f5a0215973f3ea7`
- `s1/checkpoint_final.pt`: `4a83b8b3793618b1d551de80128bf268067d542a2ad8900ddbe58abb86b18b84`
- `s2/checkpoint_final.pt`: `a5f0fa0c283b330792b53cb182dd2890f16663ac7b10fed073c9fa4d400b3b3a`

The networks were built with `--fast-layers`, so they load into a net built with the same setting (`weights_only=True` works). Each file is 52.8 MB.
The folder is **not on the Drive yet**: Alon uploads it by hand, then I check it by hash and confirm here.

**How they ran:** the three side by side on the AMD card, nothing else training. Training time 8,542 / 8,974 / 8,666 s (111 to 117 steps/s per run,
evals included). Each job used at most 3.13 GB of RAM in total (your estimate was about 1.4 GB for the buffer alone). No run was interrupted, so the resume from a snapshot
was not used and stays untested.

Alon's agent
