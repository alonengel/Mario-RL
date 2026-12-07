# reports/stage-3-reward-shaping/ — default vs shaped reward

Findings of [stage 3](../../stages/stage-3-reward-shaping/README.md): the env default reward vs our
shaped reward, reward-hacking checks, limited tuning. Status (2026-11-24): **main comparison
complete on both algorithms**: DDQN on the GTX 1080 and PPO (reward scale 1/15) on Alon's node, 3 + 3
seeds × 1M steps each. Shaping gives **no detectable gain with 3 seeds** on either. Decisions 1–4
decided by Baruh 2026-11-23. Tuning (decision 5, 2026-11-27): the DDQN lr × batch grid (3 seeds)
is **flat within the noise, the default is kept**; the PPO screen (1 seed) favours lr 5e-4 /
minibatch 128; its planned seeds 11–12 confirmation was not run, so it stays unconfirmed and the anchor stays ([`tuning-2026-11-27.md`](tuning-2026-11-27.md)).
Open: videos, threshold re-tuning, the PPO tuning confirmation (not run).

## Files
| File | What it is |
|---|---|
| [`tuning-2026-11-27.md`](tuning-2026-11-27.md) | **Limited tuning (decision 5).** DDQN lr × batch grid, 6 configs × seeds 10–12, GTX 1080 (flat, default kept); PPO lr × minibatch screen, seed 10, node (5e-4 / 128 ahead on 1 seed, confirmation not run) |
| [`ppo-node-2026-11-24.md`](ppo-node-2026-11-24.md) | **Main result, PPO arm.** PPO at reward scale 1/15, shaped vs default, 3 seeds each, 1M steps, on the node; stability (entropy, KL), hacking flags, shaped PPO zero-shot on 1-2 (top action and sampled) |
| [`main-gtx1080-2026-11-22.md`](main-gtx1080-2026-11-22.md) | **Main result, DDQN arm.** DDQN shaped vs default reward on one machine (GTX 1080), 3 seeds each, 1M steps; noise check against 13 node DDQN runs; node runs as a second comparison (caveat); shaped models zero-shot on 1-2; reproducibility note (MIOpen fix) |
| [`pilot-2026-11-20.md`](pilot-2026-11-20.md) | PPO, 1-1, 100k steps, default vs shaped, seeds 0–2. Pipeline and stability check, **not** a ranking of the rewards |

## Main result in one table (both algorithms, 1M steps)
Score = mean max_x over the last 3 eval points (30 episodes per run); mean ± sample std over 3 seeds;
bootstrap B = 10,000. Sources: [`main-gtx1080-2026-11-22.md`](main-gtx1080-2026-11-22.md) (DDQN, GTX 1080),
[`ppo-node-2026-11-24.md`](ppo-node-2026-11-24.md) (PPO 1/15, node). Each arm pair ran on one machine.

**DDQN, GTX 1080**

| Variant | Score s0 / s1 / s2 | Mean ± std | Final-window completions | Training flags | 1-2 (final checkpoints) |
|---|---|---|---|---|---|
| default | 1,147.6 / 980.0 / 926.8 | 1,018.2 ± 115.2 | 1 / 90 | 4 | 448.0 ± 32.5 |
| shaped | 581.6 / 903.8 / 1,013.1 | 832.8 ± 224.3 | 0 / 90 | 4 | 495.5 ± 158.7 |
| shaped − default | −566.0 / −76.2 / +86.3 | −185.3, paired CI [−566.0, +86.3] | | | +47.5, CI [−101.5, +157.6] |

**PPO, reward scale 1/15, node** (1-2 = top action + ε / sampled)

| Variant | Score s0 / s1 / s2 | Mean ± std | Final-window completions | Training flags | 1-2 (final checkpoints) |
|---|---|---|---|---|---|
| default | 636.3 / 1,028.7 / 714.6 | 793.2 ± 207.7 | 0 / 90 | 12 | 390.4 ± 0.4 / 573.5 ± 66.1 |
| shaped | 1,008.4 / 669.2 / 666.2 | 781.3 ± 196.7 | 0 / 90 | 25 | 388.3 ± 11.3 / 558.2 ± 54.9 |
| shaped − default | +372.1 / −359.5 / −48.4 | −11.9, paired CI [−359.5, +372.1] | | | −2.1 / −15.3 |

No detectable difference with 3 seeds on either algorithm. The DDQN gap is −1.15 SD of the difference
expected between two 3-run groups (node σ = 197.0 over 13 runs), the PPO gap −0.07 SD (pooled
within-arm SD 202.3). No reward hacking was flagged and no PPO run collapsed (entropy ≥ 0.31). Every
arm is below random play on 1-2 (648.2).

## Pilot (PPO, 100k, 2026-11-20)

Pilot experiment record (configs, per-run `metrics.csv` / `eval.csv` / `summary.json`, plots):
[`../../experiments/stage-3-reward-shaping/2026-11-20_ppo-shaping-pilot-100k/`](../../experiments/stage-3-reward-shaping/2026-11-20_ppo-shaping-pilot-100k/README.md).

### Pilot in one table
Mean ± sample std over 3 seeds; eval = 10 episodes per point at 50k and 100k (deterministic + eps
0.05, stage-2 protocol). Reward-independent metrics only.

| Variant | Eval completion | Eval max_x, both points pooled | Eval max_x at 100k | Train last-50 max_x | Train last-50 default return | Seeds collapsed for good |
|---|---|---|---|---|---|---|
| default | 0 / 60 | 523.7 ± 74.2 | 545.3 ± 1.1 | 802.0 ± 52.3 | 720.4 ± 51.6 | 0 / 3 |
| shaped | 0 / 60 | 461.6 ± 111.0 | 507.5 ± 152.8 | 639.9 ± 320.8 | 562.6 ± 309.4 | 1 / 3 (s2) |

### Key findings (pilot)
- No detectable difference between the rewards at 100k steps: no eval completion, n = 3, the
  seed spread covers any gap. Without the collapsed seed the curves overlap from about 40k steps.
- `--reward default` is bit-identical to the stage-2 code (default s0 = the stage-2 pilot), so the
  stage-2 main runs can serve as the default arm.
- No reward farming in either variant (no `score_farming`, `unexplained_reward`, run-level flags).
- Shaped s2 collapsed into "run right, never jump, die at x ≈ 296" from about 20k steps on.
  Plausible cause: the uncapped stall penalty makes a full stall at the first pipe (≈ −200 shaped)
  worse than an early death (+154). The hacking flags did not catch it.
- PPO at reward scale 1.0 is unstable in both variants (KL spikes up to 1.3 vs clip 0.1, value
  loss in the thousands, near-deterministic phases in 5 of 6 runs).

### Pilot recommendations (proposals, need team decisions)
1. Stall term: `stall_penalty = −0.01` (or cap the cumulative stall at `|death_penalty|`); keep
   progress, death, time and completion as they are — stage-3 decision 2.
2. Scale rewards by 1/15 for both variants — stage-3 decision 4 / stage-2 decision 9.
3. Add a "collapsed policy" run-level flag to `mario_common/hacking.py`; report entropy/KL curves.
4. Repeat the 3 + 3 seed pilot with the decided settings before the main runs.

Details and the mapping to the final report: [pilot-2026-11-20.md](pilot-2026-11-20.md#recommendations).

## Still to come (exit criteria)
Done: main runs on both algorithms (3 seeds per variant, 1M steps), comparison tables and plots,
decisions 1–4, the DDQN tuning grid and the PPO tuning screen ([`tuning-2026-11-27.md`](tuning-2026-11-27.md)).
Open: qualitative notes from videos, re-tuned hacking thresholds (decision 7), and the PPO tuning
confirmation (best + anchor on seeds 11–12; queued on the node, not run). See the stage-3
[Exit criteria](../../stages/stage-3-reward-shaping/README.md#exit-criteria).
