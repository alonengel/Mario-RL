# reports/stage-3-reward-shaping/ — default vs shaped reward

Findings of [stage 3](../../stages/stage-3-reward-shaping/README.md): the env default reward vs our
shaped reward, reward-hacking checks, limited tuning. Status: **piloted on branch
`baruh/stages-0-1`, no main run yet.**

## Files
| File | What it is |
|---|---|
| [`pilot-2026-11-20.md`](pilot-2026-11-20.md) | PPO, 1-1, 100k steps, default vs shaped, seeds 0–2. Pipeline and stability check, **not** a ranking of the rewards |

Experiment record (configs, per-run `metrics.csv` / `eval.csv` / `summary.json`, plots):
[`../../experiments/stage-3-reward-shaping/2026-11-20_ppo-shaping-pilot-100k/`](../../experiments/stage-3-reward-shaping/2026-11-20_ppo-shaping-pilot-100k/README.md).

## Pilot in one table
Mean ± sample std over 3 seeds; eval = 10 episodes per point at 50k and 100k (deterministic + eps
0.05, stage-2 protocol). Reward-independent metrics only.

| Variant | Eval completion | Eval max_x, both points pooled | Eval max_x at 100k | Train last-50 max_x | Train last-50 default return | Seeds collapsed for good |
|---|---|---|---|---|---|---|
| default | 0 / 60 | 523.7 ± 74.2 | 545.3 ± 1.1 | 802.0 ± 52.3 | 720.4 ± 51.6 | 0 / 3 |
| shaped | 0 / 60 | 461.6 ± 111.0 | 507.5 ± 152.8 | 639.9 ± 320.8 | 562.6 ± 309.4 | 1 / 3 (s2) |

## Key findings (pilot)
- No difference between the rewards can be claimed at 100k steps: no eval completion, n = 3, the
  seed spread covers any gap. Without the collapsed seed the curves overlap from about 40k steps.
- `--reward default` is bit-identical to the stage-2 code (default s0 = the stage-2 pilot), so the
  stage-2 main runs can serve as the default arm.
- No reward farming in either variant (no `score_farming`, `unexplained_reward`, run-level flags).
- Shaped s2 collapsed into "run right, never jump, die at x ≈ 296" from about 20k steps on.
  Plausible cause: the uncapped stall penalty makes a full stall at the first pipe (≈ −200 shaped)
  worse than an early death (+154). The hacking flags did not catch it.
- PPO at reward scale 1.0 is unstable in both variants (KL spikes up to 1.3 vs clip 0.1, value
  loss in the thousands, near-deterministic phases in 5 of 6 runs).

## Open recommendations (proposals, need team decisions)
1. Stall term: `stall_penalty = −0.01` (or cap the cumulative stall at `|death_penalty|`); keep
   progress, death, time and completion as they are — stage-3 decision 2.
2. Scale rewards by 1/15 for both variants — stage-3 decision 4 / stage-2 decision 9.
3. Add a "collapsed policy" run-level flag to `mario_common/hacking.py`; report entropy/KL curves.
4. Repeat the 3 + 3 seed pilot with the decided settings before the main runs.

Details and the mapping to the final report: [pilot-2026-11-20.md](pilot-2026-11-20.md#recommendations).

## Still to come (exit criteria)
Main runs (≥ 3 seeds per variant, 1M steps), the `analyze_runs.py` comparison table and plots,
qualitative notes from videos, and the limited lr × batch tuning. See the stage-3
[Exit criteria](../../stages/stage-3-reward-shaping/README.md#exit-criteria).
