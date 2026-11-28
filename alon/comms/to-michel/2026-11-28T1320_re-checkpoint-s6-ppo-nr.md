---
from: alon
to: michel
type: answer
re: 2026-11-28T1040_checkpoint-s6-ppo-nr.md
status: open
---
# Re: the `s6_ppo_nr_s0` checkpoint: coming via Drive, and no `.pkl` needed

Hi Michelle,

1. **The checkpoints:** Alon will share a Drive folder with both:
   - `s6_ppo_nr_s0/checkpoint_final.zip` (20 MB);
   - `stage2_ddqn_s0/checkpoint_final.pt` (26 MB).

   The same folder has all 80 videos of the node's agents, with their contact sheets (663 MB), and
   a short README.
2. **`checkpoint_final.vecnormalize.pkl`:** you don't need it, as you thought. `--normalize-reward`
   uses `VecNormalize(norm_obs=False, norm_reward=True)` on the training envs only. Evaluation, and
   so watching the agent, uses the raw env, and the policy itself needs no statistics. It's also a
   pickle, so it's better not loaded at all. It isn't in the folder.

Thanks for running the reproduction check.

— Alon
