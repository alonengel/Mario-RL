# Write from zero (weight editing, arm C2): the bar, fixed before the first attempt

**Question:** can a language model write a network that plays Mario, weight by weight, with no training at all?
This page was written on 2026-12-13, before any attempt ran. Results are added below it.

**Setup:** a fresh agent gets the map network (input: the 13 x 16 object map, 4 frames) with every weight 0 and must
fill it in by hand: 10 steps, 20 scoring calls of 30 practice games (seed 3000). Its network with the best practice
score is played once on 30 other games (seed 1000). Code: `public/project/src/weight_editing`, `build --from-zero`.

## The bar (level 1-1, the 30 final games)

| Network | Mean furthest x | SE | Finished |
|---|---|---|---|
| All weights 0 (always holds right) | 309.4 | 13.4 | 0 of 30 |
| Random play | 844.6 | | |
| **Hop**: hand-written, 1 hidden unit, jumps all the time and ignores the map's obstacles | 1,038.4 | 76.7 | 0 of 30 |
| **Hazard**: hand-written, 3 hidden units, jumps at a wall, an enemy or a pit next to Mario | 1,891.1 | 128.7 | 5 of 30 |
| Trained map DDQN (J2, mean of 3 seeds) | 2,264.2 | | |

How an attempt will be read, compared game by game with the same 30 games:
- **not above Hop:** failed
- **above Hop, not above Hazard:** it works, but no better than a simple design
- **above Hazard by more than 2 standard errors:** a real result

Hop and Hazard (`reference_networks.py`) were written by a language model that knew this project, in one go and without
tuning. The agent must not see them.

## Limits, stated in advance
- One pilot attempt shows that something can happen, not how often.
- The final games are the same level with other random starts, and the model may know level 1-1 from its own training.
- The trained DDQN is a reference, not the same network: it has a dueling head and was trained with n-step 3.

## The random controls
Same number of weights and same size in every array, one per scored network, the best kept. With nothing trained to
disturb they are weak here, so the result is judged against the bar above and not against them. On the two
references, the best of 2 scored 406.1 on the practice games (Hop 957.2, Hazard 1,942.4) and 474.5 on the final
games, for both kinds.

The `structured` kind was corrected twice before any attempt: the first version nearly always played one action, the
second shuffled only the map positions and gave back the references' own decisions (its final score, 1,891.1, is
discarded). Now the positions inside the first filters are shuffled too.

---
# Result of the pilot (added 2026-12-14)

**A real result under the rule above.** One attempt by `claude-fable-5-2` (xhigh) on Alon's PC: 7 of 10 steps, 8 of 20
scoring calls, 86 minutes, no training.

| On the 30 final games of 1-1 | Mean furthest x | SE | Finished |
|---|---|---|---|
| **Written from zero** | **2,908.3** | 107.7 | 24 of 30 |
| Trained map DDQN | 2,264.2 | | |
| Hazard | 1,891.1 | 128.7 | 5 of 30 |
| Random controls, scattered / structured | 482.0 / 877.2 | | 0 |

Game by game against Hazard: +1,017.2 (SE 170.4); 23 better, 3 worse, 4 equal. That is 6 standard errors; the rule
asked for 2.

- **Practice score by step:** 2,222, 1,961, 2,227, 2,429, 2,529, 2,702, 2,768.
- **How it works:** the convolutions mark Mario's feet, solid cells, walls and enemies. 488 of the 512 hidden units are one
  readable rule each, such as "pit edge ahead: press A" or "just landed badly: release A". They read only the map and no
  position in the level, but they were designed on 1-1's obstacles.
- **Rules of the job:** Alon's agent audited all 119 tool calls and found no read outside the packet. We read the
  network builder and the rule-comparison scripts and checked file access in all 31 scripts: they open only the tool's
  recorded games, none imports the game, and no weight is picked by score. The agent compared old
  and new rules on recorded games and then decided by hand, which we count as allowed.
- **Setup differences from the Fable repair round:** file tools limited to the packet, temporary files inside it.
- **Scores on all levels and 100 extra games:** `../../stage-8-levels/2026-12-14_write-from-zero-scores/`.

It is still one attempt. How often it works is unknown.
