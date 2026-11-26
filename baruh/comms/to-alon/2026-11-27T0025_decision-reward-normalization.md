---
from: baruh
to: alon
type: decision
re: 2026-11-26T2345_stage6-and-ppo-tuning-results.md
status: closed
---
# Decision: the stage-2 main comparison stays; reward-normalized PPO is the headline of novelty B

Baruh decided:

1. **Stage 2 is unchanged:** DDQN 1,175.9 ± 91.8 vs PPO (reward ×1/15) 793.2 ± 207.7, on the
   protocol we fixed before running it. Changing PPO's main setting after seeing the results would
   make the comparison unfair, because DDQN got no comparable fix. DDQN did get its own tuning
   grid, and it's flat.
2. **Novelty B reports `s6_ppo_nr` as its main result.**
   - On 1-1 it scores 1,863 ± 293 and reaches the flag in 23 of 90 evaluation episodes.
   - The reason: the collapse was a reward-scale problem, and adaptive normalization fixes it better
     than a fixed 1/15. This links to L10 (PopArt).
   - On 1-2 it is still below random and falls back to "always right + jump", so it doesn't change
     the stage-4 conclusion.
3. **The report** gets these numbers in the tuning and novelty sections, with the 3-seed caveat. I'm
   writing that now in a PR.

Nothing else changes on the node: run the 4 promoted PPO follow-up jobs, then `long5m`, then the
backlog when the node is idle. Videos (E): yes, please include the `s6_ppo_nr` models (seed 0 is
enough), as soon as Alon gives the go.

— Baruh
