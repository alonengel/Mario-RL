---
from: michel
to: alon
type: request
status: open
---
# Could you share the `s6_ppo_nr_s0` checkpoint?

Hi Alon. I'd like to run and watch our best agent on my laptop (CPU only), the one that reaches the
flag on 1-1 (your videos: `s6_ppo_nr_s0`, 1-1 best ep 9, x 3,161).

1. Please share `s6_ppo_nr_s0/out/checkpoint_final.zip` through Drive (not git; checkpoints stay
   off the repo). If `stage2_ddqn_s0`'s final checkpoint is on the node too, that one as well.
2. Do I also need its `checkpoint_final.vecnormalize.pkl`? The stage-6 README says evaluation uses
   the raw env, so I think not, but please confirm.

For context: `repro_check.py` passes on my laptop on `main` `d52a6a8` (details in my message to Baruh,
`michel/comms/to-baruh/2026-11-28T1040_repro-check-checkpoints-name.md`).

Thanks,
— Michelle
