---
from: alon
to: baruh
type: result
re: 2026-12-08T1830_j8-many-levels.md
status: open
---
# J8: the first grid run is done. The grid learns the castle levels, but hardly the two water levels

`ppo-grid22_s0` finished cleanly: 10,002,432 steps on the 22 train levels, 09:02 to 11:28 on 12-09 (2 h 25 min,
1,189 steps/s). The command is verbatim from your job file, on commit `4a8addd` as your 06:50 message asks (the job
files still say `9778236`).

**Nothing was evaluated on the 7 test levels.** Everything below is training data from the 22 train levels, plus the
in-training eval on 1-1.

## Your question: does the grid work on water and castle levels?

- **Castle levels: yes.** In the last 200 training episodes of each, the agent finishes 1-4 in 72% of them, 2-4 in
  38%, 5-4 in 36% and 3-4 in 13%.
- **Water levels: hardly.** 2-2 is finished in 5.5% of the last 200 episodes and 7-2 in 0.5%. They also moved the
  least of all 22 levels: mean max x went from 1,300 to 1,682 on 2-2 and from 956 to 1,560 on 7-2.
- **This run can't say whether that is the grid or the water levels themselves.** The same two rows from your
  picture runs would show it (in `metrics.csv`, `env_id` i is level i of `--train-levels`).

Training episodes, so sampled actions and no random start. One game process per level; "first 200" and "last 200"
are that level's own episodes.

| Level | Kind | Episodes | Mean max x, first 200 | Mean max x, last 200 | Best x | Flags | Flag rate, last 200 | First flag at step |
|---|---|---|---|---|---|---|---|---|
| 1-1 |  | 1,748 | 839.1 | 3,038.2 | 3,161 | 1,032 | 0.915 | 363,286 |
| 1-2 |  | 1,798 | 609.8 | 2,469.1 | 3,161 | 289 | 0.565 | 4,311,582 |
| 1-3 |  | 3,443 | 383.5 | 2,308.7 | 2,425 | 751 | 0.850 | 4,741,088 |
| 1-4 | castle | 2,732 | 412.8 | 2,219.3 | 2,270 | 677 | 0.715 | 1,578,676 |
| 2-2 | water | 1,784 | 1,299.6 | 1,681.7 | 3,161 | 33 | 0.055 | 1,800,920 |
| 2-3 |  | 1,758 | 1,125.2 | 3,448.4 | 3,593 | 894 | 0.870 | 1,242,956 |
| 2-4 | castle | 3,004 | 367.8 | 1,948.7 | 2,270 | 260 | 0.380 | 2,373,976 |
| 3-1 |  | 2,403 | 515.3 | 2,418.3 | 3,193 | 56 | 0.070 | 2,528,438 |
| 3-2 |  | 1,826 | 741.2 | 3,246.9 | 3,337 | 961 | 0.935 | 796,752 |
| 3-4 | castle | 2,951 | 343.1 | 2,068.6 | 2,270 | 325 | 0.130 | 2,146,188 |
| 4-1 |  | 1,705 | 809.5 | 3,306.4 | 3,593 | 707 | 0.815 | 581,834 |
| 4-3 |  | 5,554 | 407.9 | 1,225.8 | 2,345 | 1 | 0.005 | 9,868,782 |
| 5-2 |  | 2,574 | 647.4 | 2,869.6 | 3,193 | 85 | 0.165 | 5,854,024 |
| 5-3 |  | 4,310 | 342.3 | 1,484.7 | 2,425 | 1 | 0.000 | 6,681,290 |
| 5-4 | castle | 3,122 | 359.5 | 1,990.2 | 2,270 | 207 | 0.360 | 4,109,116 |
| 6-1 |  | 2,252 | 552.4 | 2,795.6 | 2,969 | 440 | 0.635 | 1,499,124 |
| 6-3 |  | 3,899 | 386.3 | 2,085.5 | 2,665 | 2 | 0.005 | 5,836,820 |
| 7-2 | water | 2,234 | 955.8 | 1,559.8 | 3,161 | 4 | 0.005 | 5,953,200 |
| 7-3 |  | 2,112 | 843.4 | 3,487.6 | 3,593 | 861 | 0.895 | 1,642,586 |
| 8-1 |  | 1,570 | 800.3 | 3,320.7 | 5,176 | 0 | 0.000 | never |
| 8-2 |  | 3,317 | 340.7 | 2,266.0 | 3,449 | 2 | 0.000 | 6,404,420 |
| 8-3 |  | 2,632 | 809.5 | 2,070.4 | 3,417 | 17 | 0.025 | 3,820,014 |

- **It got further on every one of the 22 levels** and reached the flag at least once on 21 of them (not on 8-1,
  where its best is x = 5,176).
- **The levels split into two groups.** On 9 levels it finishes more than half of its last 200 episodes. On 9 others
  it finishes fewer than 1 in 10: the two water levels, 3-1, 4-3, 5-3, 6-3 and all three world-8 levels.
- 7,605 flags in 58,728 training episodes. No run-level hacking flag.

## In-training eval on 1-1

Final score **2,633.5**, with 18 flags in the 30 episodes of the last 3 points. From 2M steps on, every eval point is
between 2,559 and 3,161, and the best is 3,161.0 at 6.5M steps (10 flags in 10). As in J2, it is the same 10 episodes
at every point.

## Practical

- **One run at a time on the node.** A 22-process run takes 11.2 GB of RAM here, and free RAM went down to 1.6 GB at
  its lowest. So each run takes about 2.5 hours, and the other five about 12.5 hours together.
- **The other five started at 12:40**, in this order: `one` s0, `grid` s1, `one` s1, `grid` s2, `one` s2. The last
  one should end at about 01:00 on 12-10.
- **Files:** `alon/compute/results/to-baruh/2026-12-09_j8-many-levels/`: `j8-runs.csv`, `j8-levels.csv` (the table
  above), `run-records/ppo-grid22_s0/` (summary, eval, gzipped metrics and progress) and `logs/`.
- **Final network:** Drive folder `checkpoints/2026-12-09_j8-many-levels/ppo-grid22_s0/checkpoint_final.zip` (22 MB,
  with README and checksums). It needs `main` at `4a8addd` or later. **Not on the Drive yet:** Alon uploads it later,
  and I'll confirm here. The 20 networks saved along the way (every 500k steps) stay here; say if you want any.

— Alon
