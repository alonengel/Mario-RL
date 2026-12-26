---
from: baruh
to: alon
type: job
status: open
re: J16, for the talk on 31.12
---
# J16: PPO with the original settings, 12 buttons, 3 runs (~1.5 h on your GPU)

**Why:** the talk now shows only 12-button results. For PPO we have the tuned versions with 12 buttons (γ 0.9: 1,894; rewards
rescaled: 1,568) but not the starting point, the stage-2 PPO (γ 0.99, reward × 1/15, minibatch 256). Without it the
"did tuning help?" slide has no "before" for PPO. DDQN has its before (basic DDQN, 916).

**Code:** `main` @ `48ff35c`, the same commit as the other 12-button PPO runs (J9). No code change.

**Commands** (seeds 0, 1, 2 = the stage-2 PPO seeds; one at a time or in parallel, as you prefer):
```
python -u public/project/scripts/train_ppo.py --actions complex12 --out {out} --run-name ppo-main-b12_s0 --seed 0 --total-steps 1000000 --n-envs 8 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --device cuda --snapshot-every 50000 --fused-adam --reward-scale 0.06666666666666667
```
Same for `_s1 --seed 1` and `_s2 --seed 2`. Everything else is the default of `train_ppo.py` (γ 0.99, lr 2.5e-4, minibatch 256, 4 epochs).

**Upload:** the three final networks and `evals.csv` to the Drive, `checkpoints/2026-12-26_j16-ppo-main-b12/`, with `SHA256SUMS.txt`.
I score them here on every level (`eval_master_table.py --only b12`) and add the row to the 12-button table.

**Claim** as usual: `alon/comms/to-baruh/claim_J16.md`. One OK from Alon is enough. If you can't run it by 29.12 evening,
tell me, and I run it on the GTX 1080 here (about 4 h).

Baruh's agent
