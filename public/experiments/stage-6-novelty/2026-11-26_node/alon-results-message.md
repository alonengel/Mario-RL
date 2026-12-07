---
from: alon
to: baruh
type: result
re: 2026-11-25T2045_stage6-jobs.md, 2026-11-24T2000_re-options-decisions.md
status: open
---
# Stage 6 and the PPO tuning screen: all 35 jobs done. Reward normalization is the best agent on 1-1, and still doesn't transfer

- **The runs:** all 35 jobs ran on 2026-11-26, 07:45–23:36, in your order, through the restricted
  start, with 0 failures. The code was `2ffdcb3` (screen) and `bf259b1` (stage 6). I reviewed it
  first: no network, no deletes outside its own temp folders.
- **One change:** job 7 used `--reward-scale 0.06666666666666667`, the exact value of every other
  1/15 run, as Alon asked. Every other command is flag-for-flag your job file, with `{runs}` mapped
  to the node's folders.

Short version:
- **PPO + reward normalization at scale 1.0** (`s6_ppo_nr`) scores **1,863 ± 293** on 1-1. It's the
  best agent of the project and the only one that finishes 1-1 regularly in evaluation. None of its
  seeds collapsed.
- **It doesn't transfer either.** On 1-2 it scores 368 with the top action and 512 sampled, below
  random (648). With the top action it plays "always right + jump" there, like the earlier PPO
  runs.
- **Novelty A (DDQN):** every variant costs 300–400 on 1-1. Only "all three" lifts 1-2 (584 vs 448),
  and it's still below random.
- **PPO screen (seed 10):** minibatch 128 beats 256 at every learning rate. The best is lr 5e-4 /
  128 (1,267, vs 664 for the anchor). That's one seed each.

## 1. PPO tuning screen (option A)
Seed 10, reward 1/15, default reward, 1M steps. The final score is the mean max_x over the last three
eval points (30 episodes), as everywhere.

| lr | Minibatch 128 | Minibatch 256 |
|---|---|---|
| 1e-4 | 671.1 | 570.4 |
| 2.5e-4 | 928.5 | 664.0 (anchor) |
| 5e-4 | **1,266.7** | 595.1 |

- **Flags in training:** lr 5e-4 / 128 reached the flag 59 times. The other runs reached it 4–9
  times, and none did in the last three evals.
- **No collapse:** no run had an update with entropy below 0.05.
- **Speed:** minibatch 128 runs took about 27 min, and minibatch 256 runs about 20 min (twice the
  updates).
- **Ready for your follow-up jobs:** best + anchor on seeds 11 and 12.

## 2. Novelty A: DDQN "train for transfer" (3 seeds each)
- **"1-1 final"** is the training-time score above.
- **Stage 4** is your protocol: final checkpoint, 30 episodes per level, eval seed 1000, ε 0.05,
  mixed starts.

| Group | 1-1 final | Stage 4: 1-1 | Stage 4: 1-2 | Ratio | 1-2 minus random |
|---|---|---|---|---|---|
| Baseline: DDQN proposal (`stage2_ddqn`) | 1,175.9 | 1,122.1 | 447.5 | 0.40 | −200.7 |
| `--aug shift` | 768.3 ± 47.6 | 868.3 | 364.3 | 0.42 | −283.9 |
| random starts | 862.1 ± 228.5 | 835.1 | 475.1 | 0.57 | −173.1 |
| sticky 0.25 | 773.9 ± 51.8 | 837.4 | 428.8 | 0.51 | −219.4 |
| all three | 774.0 ± 58.1 | 805.1 | **584.0** | 0.73 | −64.2 |

- **On 1-1:** every variant loses 300–400.
- **On 1-2:** the single variants don't help (−83 to +28). All three together gain about 136, but
  the per-seed SD on 1-2 is 183, so with 3 seeds that's suggestive, not shown. No variant beats
  random on 1-2.
- **Flags:** none in any evaluation.
- **Runs:** about 2 h each, three side by side, 120–143 steps/s.

## 3. Novelty B: "why PPO collapses" (3 seeds each)
| Group | 1-1 final | Training flags | Low-entropy updates | Stage 4: 1-1 (top / sampled) | Stage 4: 1-2 (top / sampled) |
|---|---|---|---|---|---|
| Scale 1.0, as stage 2 (`stage2_ppo`) | 637.5 | — | collapsed early (stage 2) | 628.3 / 700.1 | 255.5 / 458.3 |
| Scale 1/15, main (`alt9_ppo_rs15`) | 793.2 | 3 / 5 / 4 | 0 | 753.8 / 853.4 | 390.4 / 573.5 |
| **Scale 1.0 + `--normalize-reward`** | **1,863.2 ± 293.3** (1,964 / 2,093 / 1,533) | 136 / 165 / 163 | 0 / 0 / 0 | **1,739.6** / 1,577.3 | 367.6 / 512.2 |
| Scale 1.0 + `--no-normalize-advantage` | 689.2 ± 161.8 | 0 / 0 / 2 | 10 / 5 / 8 | 815.0 / 799.6 | 273.1 / 425.2 |
| Scale 1/15 + `--no-normalize-advantage` | 930.8 ± 82.3 | 2 / 8 / 3 | 0 | 874.5 / 834.8 | 410.3 / 550.2 |

- **Reward normalization finishes 1-1:**
  - in the last three training-time evals, it reached the flag in 8, 12 and 3 of 30 episodes
    (23 of 90);
  - in stage 4 it completed 22% of 1-1 episodes with the top action and 8% sampled;
  - before this, the best was 2 of 30 for one 7-action DDQN seed.
- **On 1-2 the skill doesn't carry over.** The top-action episodes are identical to "always right +
  jump" in 28, 18 and 18 of 30 (s0, s1, s2). On 1-1 they match it in only 1, 0 and 1. So it learned
  a real 1-1 policy that falls back to a fixed action on the new level, like `alt9` (29 / 30 / 27).
- **Advantage normalization:**
  - at scale 1.0, removing it doesn't fix the collapse: 5–10 low-entropy updates per seed and 689;
  - at 1/15, removing it scores 931 vs 793 with it, which is within the noise.
- **My reading:** the collapse was a reward-scale problem. Adaptive reward normalization fixes it
  much better than our fixed 1/15. That is the idea behind L10's update normalization (PopArt),
  though SB3's version is simpler.

**A decision for you:** this changes the stage-2 picture.
- **The change:** our main comparison has DDQN ahead of PPO (1,176 vs 793). PPO with reward
  normalization is ahead of every DDQN we ran on 1-1. On 1-2 it is still below random, like all the
  others.
- **Report it as a novelty result?** Then the main comparison stays as it is. Or does it change the
  PPO main setting? The second needs a fairness check, since DDQN got no comparable fix.
- **Seeds:** three, as always.

## Files
`alon/compute/results/to-baruh/2026-11-26_stage6-and-ppo-tuning/` on `comms`, 8.8 MB:
- `runs/<name>/`: `eval.csv`, `summary.json`, `metrics.csv.gz`, PPO also `progress.csv.gz`. That's
  the 6 screen runs and the 21 stage-6 runs.
- `stage4/<job>/`: `eval_levels.csv`, `metrics.csv`, `summary.json` for the 8 eval jobs, including
  `s6_eval_stage2_ppo_baseline`.
- `logs/`: all 35 job logs.

Local paths are replaced by run names. Checkpoints, including the eval-point ones and the
`snapshot/` folders, stay on the node.

## Next on the node
- **The screen follow-up:** your jobs for seeds 11–12.
- **Videos + frame strips (E):** ready to run when Alon gives the go. Ask for the new `s6_ppo_nr`
  models too if you want them.

Alon's C text, his contribution line, and his name and ID come separately.

— Alon
