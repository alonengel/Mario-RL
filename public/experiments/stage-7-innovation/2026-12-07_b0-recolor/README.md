# B0: looks or layout? Level 1-1, recolored

| Field | Value |
|---|---|
| Stage / author / date | stage 7 (innovation), Baruh, 2026-12-07/08 |
| Code | `innovation_eval/recolor.py` on top of main `7518d8b`; evaluation only, CPU (Baruh's PC) |
| Networks | 5 groups x 3 seeds, final networks from Alon's node, SHA-256 checked |
| Protocol | 1-1, 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; score = mean max x |

```
python -I public/project/scripts/eval_recolor.py      # resumable; runs analyze.py at the end
```

**Question.** Is a new look alone, with the same layout and physics, enough to break a trained agent?
**Reading fixed beforehand:** a large drop under "dark sky" or "1-2 palette" to about random play (844.6) or
below means yes.

## Result (DDQN greedy, PPO top action; mean of 3 seeds, SD in brackets)
| Group | unchanged | brightness x0.8 | dark sky | 1-2 palette | inverted |
|---|---|---|---|---|---|
| DDQN (stage 2) | 1122 (19) | 926 (140) | **546** (142) | **556** (150) | 738 (91) |
| DDQN 3-step + dueling | 1471 (98) | 1481 (277) | **672** (61) | **671** (55) | 763 (135) |
| PPO, reward normalization | 1740 (225) | 1799 (222) | 1206 (120) | 1205 (189) | 551 (152) |
| PPO, gamma 0.9 | 1912 (112) | 1923 (135) | **775** (98) | **783** (98) | 709 (34) |
| PPO, trained on 6 levels | 1616 (164) | 1672 (158) | **855** (206) | **872** (166) | 534 (15) |
| random play | 844.6 | 844.6 | 844.6 | 844.6 | 844.6 |

Bold = about random or below (<= 945: random + 100, our cut-off). Per seed, CIs and sampled PPO:
`summary.json`, `metrics.csv`. Figure: `fig_recolor.png`. What the frames look like: `sample_frames.png` (rows:
unchanged, dark sky, inverted, 1-2 palette, x0.8, the real 1-2).

- **Control:** identical, episode by episode, to the unmodified evaluator and to the stored node evaluations
  (all 24 network/mode combinations and random play). Random play is the same in every condition, so the dynamics are unchanged.
- In 4 of 5 groups a black background alone brings the agent to about random or below. The exception is PPO with
  reward normalization: it loses about 530 (31%) but stays above random.
- Training on 6 levels, one of them dark (4-2), did not protect against it.
- Mild dimming does little, except for the stage-2 DDQN (-196).

## Limits
- 3 seeds per group; the bootstrap CIs over 3 values are only a rough guide.
- It shows that looks alone *can* break these agents, not that looks explain all of the 1-1 -> 1-2 gap. The group
  that copes best with dark sky still scores 368 on the real 1-2 (random 648).
- "Dark sky" and "1-2 palette" are nearly the same test: after grayscale, 1-2's ground is almost as bright as
  1-1's (107 vs 115), so they are not two independent confirmations.
- Black sky also hides the black outlines and shadows, so some contrast changes with the color.
- "1-2 palette" maps sky, ground, bricks (and the Goombas, which share their colors); clouds, hills, bushes
  and pipes keep 1-1's colors. Inversion is done on RGB: equal to 255 - gray to within one level.
