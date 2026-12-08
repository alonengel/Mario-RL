# B4: small state space + exact solver, level 1-1

| Field | Value |
|---|---|
| Stage / author / date | stage 7 (innovation), Baruh, 2026-12-08 |
| Commit | `fe3a071` (PR #22) |
| Machine | Baruh's PC, i7-14700, CPU only, about 2 h per run |
| Runs | 3 cell sizes x seeds 0-2, 1M steps each; heavy files in `runs/stage-7-innovation/b4/` |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; score = mean max x |

```
python public/project/scripts/train_cell_solver.py --out <dir> --cells fine --seed 0 --resume --fast-cores
python public/experiments/stage-7-innovation/2026-12-08_b4-exact-solver/evaluate.py --runs <runs folder>
```

**Idea.** There is no neural network. Game states are grouped into cells (position, speed, jump state, nearest enemy; read from
game memory). Ordinary play fills a table "cell + action -> next cell", and value iteration solves that table exactly.

## Result
| Cells | Score, mean of 3 seeds (SD) | Per seed | Flag reached | Number of cells | Next cells per cell + action | Error of the plan |
|---|---|---|---|---|---|---|
| coarse | 485 (93) | 592 / 422 / 442 | 0 / 90 | 234-397 | 3.8-4.4 | 5.7-11.5 |
| medium | 2,349 (150) | 2,203 / 2,502 / 2,342 | 44 / 90 | 6,452-6,611 | 2.9-3.0 | 1.2-2.8 |
| fine | **2,606 (40)** | 2,595 / 2,650 / 2,572 | **57 / 90** | 17,168-17,717 | 2.3-2.4 | 0.3-0.6 |

Random play: 844.6. Flag: about 3,161. "Error of the plan" = mean absolute gap between the value the table predicts and the
discounted return really obtained, along one greedy episode.

- **The finer the cells, the fewer next cells, the more accurate the plan, the better the play.** With coarse cells the
  table is solved just as exactly but plays worse than random: the cells hide what matters.
- **Medium and fine score above every neural agent tested so far on 1-1** (best: 1,912, PPO gamma 0.9, same protocol).

## Limits
- **It is not a fair race against the pixel agents.** It reads game memory, its features were chosen by hand, and its cells contain the
  absolute position in the level. It memorizes 1-1 and can say nothing about another level.
- 3 seeds. The sizes were fixed before any result was seen.
- The number of next cells is an average over visited cells and depends on how often each was tried.

Files: `episodes.csv` (all 270 episodes), `metrics.csv` (every solve of every run), `summary.json`, `config.json`.
