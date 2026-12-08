# Published agents, scored in our test

| Field | Value |
|---|---|
| Stage / author / date | stage 8, Baruh, 2026-12-08 |
| Agents | [vietnh1009](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch): 31 PPO networks, one per level (7 buttons). [yfeng997/MadMario](https://github.com/yfeng997/MadMario): the PyTorch tutorial authors' Double DQN (2 buttons, 1-1) |
| Code | `eval_researchers.py`, `eval_same_noise.py`, on `9778236`. Only their weights are loaded. vietnh1009's preprocessing is re-implemented; the tutorial agent runs on our own tutorial-style pipeline (other gray weights and resize filter than MadMario's), which may cost it some score |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap. "Clean" = 1 episode with no randomness |

| Agent | 1-1 clean | 1-1, our test | 1-2, our test |
|---|---|---|---|
| vietnh1009, 1-1 network | 3,161 (flag) | **1,919** (6/30 flags) | 387 |
| vietnh1009, 1-2 network | - | - | 871 (trained there) |
| Tutorial authors | 1,413 | 1,083 (0/30) | 464 |
| **Our PPO, gamma 0.9, minibatch 128** (3 seeds) | 3,161 (flag, all 3) | **1,912** (21/90) | 412 |
| Random play (2 buttons) | - | 845 | 648 |

- **On 1-1 there is no detectable difference from the best public agent we found** (1,919 vs 1,912; difference -7, SE of the difference about 200), and neither transfers to 1-2. Our setting was the best of 12 tried on 1-1.
- The vietnh1009 rows use `episodes_same_noise.csv`: random presses come from the same 2 buttons our agents get. With random presses from its own 7 buttons it scores
  1,742 on 1-1 (`episodes.csv`).

## Limits
- One published network per level, 30 episodes: the SE is about 176 for its 1-1 mean and about 200 for the difference, so small differences mean nothing.
- They were trained without our randomness and with other rewards and step counts.
- Our 1-1 setting was the best of 12 tried, on 1-1.

- 31/31 (clean) and 44/930 (our test) are from `episodes.csv`, where its random presses come from its own 7 buttons.
