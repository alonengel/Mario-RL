# B2: PPO on an encoded state, with next-state prediction

| Field | Value |
|---|---|
| Stage / author / date | stage 7 (innovation), Baruh, 2026-12-08 |
| Commit | `19a9f79` (PR #23) |
| Machine | Baruh's PC, GTX 1080, about 30-45 min per run; evaluated on CPU |
| Runs | 4 kinds of state x seeds 0-2, PPO + reward normalization, 1-1, 1M steps; heavy files in `runs/stage-7-innovation/b2-main/` |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; score = mean max x |

```
python public/project/scripts/train_ppo.py --out <dir> --seed 0 --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --normalize-reward --device cuda --snapshot-every 50000 --encoder next.pt
```

**Idea.** From one game state only a few next states are possible. So train an encoder to predict the **next** state from the current state
and the action, freeze it, and let PPO learn from its 32 numbers instead of the picture. Controls: an autoencoder (redraws
the current picture), a random encoder, and the normal picture.

## Result on 1-1 (mean of 3 seeds, SD in brackets)
| PPO sees | Top action | Per seed | Sampled actions | Per seed | Flags (top / sampled) | Training score |
|---|---|---|---|---|---|---|
| **next-state code** | 1,862 (12) | 1862 / 1849 / 1874 | **1,803 (31)** | 1820 / 1767 / 1822 | 26 / 19 of 90 | 1,895 (148) |
| picture | 1,872 (130) | 2021 / 1780 / 1817 | 1,534 (104) | 1594 / 1414 / 1595 | 22 / 9 of 90 | 1,755 (203) |
| random code | 1,576 (134) | 1664 / 1422 / 1643 | 1,336 (56) | 1398 / 1290 / 1319 | 9 / 6 of 90 | 1,636 (257) |
| autoencoder code | 1,474 (206) | 1264 / 1483 / 1676 | 1,302 (144) | 1468 / 1232 / 1208 | 1 / 1 of 90 | 1,565 (84) |

Random play: 844.6. Training score = the last 3 evaluations during training (30 episodes).

- **Predicting the next state beats both other codes** on 1-1, in every seed pair and both ways of acting.
- **Against the picture it is a tie with the top action**, and ahead with sampled actions. It does this with 75 thousand trained weights
  instead of 1.69 million (plus 178 thousand frozen ones).
- The autoencoder is no better than a random encoder: redrawing the picture is not what the agent needs.

## No transfer (top action / sampled)
| PPO sees | 1-2 | 1-3 |
|---|---|---|
| next-state code | 329 / 505 | 296 / 301 |
| picture | 396 / 563 | 294 / 297 |
| random code | 223 / 232 | 332 / 324 |
| autoencoder code | 332 / 463 | 298 / 308 |
| *random play* | *648* | *333* |

None of them beats random play on 1-2 or 1-3. This fits `probe.json`: on 1-2, the next-state prediction is worse than simply
guessing "nothing changes".

## Limits
- **Extra experience:** the encoders were trained on 50,000 steps of play, partly by already trained agents. The picture agent had none of it.
- 3 seeds, and only one encoder per kind: a different encoder seed could change the order.
- The encoder data covers little of the level's end (0.9% of frames past x = 1,500).
- Flipping the action changes the prediction error by only 1-5%, so the code mostly captures how the scene moves rather than what the
  action does.

Files: `episodes.csv` (every evaluation episode), `metrics.csv` (training evaluations), `summary.json`, `config.json`, `probe.json`
(encoder measurements).

## Added 2026-12-09: two more encoders of each kind (answers "only one encoder per kind")
Same data, same settings, encoder seeds 1 and 2 (`-e1`, `-e2`), each with PPO seeds 0-2: 18 new runs on commit `19a9f79`,
evaluated on `4a8addd` with the same protocol. Now 9 networks per kind (3 encoders x 3 PPO seeds). The tables above stay as
they were reported; this section adds to them.

**1-1, mean of 9 networks (SD in brackets)**

| PPO sees | Top action | Sampled actions | Flags of 270 (top / sampled) | Per encoder, top action (e0 / e1 / e2) |
|---|---|---|---|---|
| next-state code | **1,686 (351)** | **1,653 (216)** | **59 / 41** | 1,862 / 1,716 / 1,480 |
| random code | 1,588 (231) | 1,379 (184) | 25 / 12 | 1,576 / 1,425 / 1,762 |
| autoencoder code | 1,523 (202) | 1,399 (127) | 19 / 8 | 1,474 / 1,556 / 1,540 |
| *picture (3 networks, from above)* | *1,872 (130)* | *1,534 (104)* | | |

- **The next-state code is still first of the three codes, but by much less.** With the top action its lead over the random
  code (98) is below one SD; one network (`next-e2` s2) fell to 776. With sampled actions the lead (274) is larger than
  either SD, and it reaches the flag 3-5 times as often.
- **The first encoder was the luckiest of the three** (1,862 against 1,716 and 1,480). So "beats both other codes in every
  seed pair" holds for e0 and e1 but not for e2, so not for the method.
- **The picture is ahead with the top action** (1,872 against 1,686). With sampled actions the next-state code is ahead (1,653 against 1,534).
- **Still no transfer.** Mean of 9 on 1-2, top / sampled: next-state 276 / 379, random 257 / 279, autoencoder 332 / 449.
  On 1-3: 311 / 309, 317 / 337, 298 / 300. All are below random play (648 and 333), except the random code with sampled actions on 1-3 (337, within noise).

File: `episodes-more-encoders.csv` (every evaluation episode of the 18 new networks: 6 evaluated in a first batch, 12 in a second).
