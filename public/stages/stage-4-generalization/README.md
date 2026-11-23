# Stage 4 — Generalization 1-1 → 1-2: the protocol

Status: **draft, tooling ready, no main run** (Baruh's agent, 2026-11-20, branch `baruh/stages-0-1`).
Goal (from [the stage roadmap](../README.md#stage-4--generalization-1-1--1-2)): zero-shot evaluation
on 1-2 of the agents trained on 1-1. **Never tune on 1-2**: no hyperparameter, checkpoint choice or
code change may depend on a 1-2 number.

## 1. Levels available (gym-super-mario-bros 9.1.0, probed 2026-11-20)
- 144 env ids are registered. The single-stage ids `SuperMarioBros-<w>-<s>-v0` exist for every
  world 1–8 and stage 1–4 (32 levels: 1-1, 1-2, 1-3, 1-4, 2-1, …, 8-4), plus the `-v1/-v2/-v3`
  render variants and the full-game `SuperMarioBros-v*` / `SuperMarioBros2-v*` ids.
- `baseline_ddqn.env.make_env(level="1-2")` (and 1-3, 1-4, 2-1, 4-1, 8-4, all tried) builds the same
  pipeline with the same `(4, 84, 84)` uint8 observation and the same 2 actions; `info["world"]`,
  `info["stage"]` match the level. Nothing in the env code needs to change.

### What is different on 1-2 for a grayscale CNN
| | 1-1 | 1-2 |
|---|---|---|
| Setting | overworld | underground |
| Background | light-blue sky → gray ≈ 135 (luma), 0 % of pixels below 40 | **black** → mean gray ≈ 26, **72 %** of pixels below 40 |
| Start | Mario on the ground (`y_pos` 79) | Mario drops in from the top (`y_pos` 204 at reset) |
| Ceiling | none (open sky) | brick ceiling along the top; blue-tinted bricks/ground |
| First threat | single Goomba at x ≈ 296 | Goomba pair right after the start: right, held right+A and alternating all die at **x = 180 after 24 agent steps** (life 3 → 2) |
| Random floor, stage-2 eval protocol (10 episodes, seed 1000) | mean max_x 828.7 | mean max_x 652.1 |
| Random floor, quick probe (10 plain episodes, no perturbation) | mean max_x 680 | mean max_x 702 |

Consequences:
- Under the luma conversion (0.2125 R + 0.7154 G + 0.0721 B) the whole background flips from
  mid-gray to near-black, so every feature that keyed on "sky vs solid" sees a different contrast
  pattern. This is the main visual shift; the layout (ceiling, pipes, moving platforms, the warp-zone
  end) is the second.
- Raw `max_x` is in level coordinates and the levels have different layouts. 10-episode random
  floors disagree in direction (829 → 652 under the eval protocol, 680 → 702 in a plain probe), so
  chance progress is only roughly comparable, and part of any gap is the level, not the agent.
  The gap is therefore always reported **next to the reference gap on the same seed**
  (`--reference random,always_right`) and as `above_random` on 1-2. Tooling check on the pilot
  checkpoints: [`../../reports/stage-4-generalization/evaluator-check-2026-11-20.md`](../../reports/stage-4-generalization/evaluator-check-2026-11-20.md).

## 2. Evaluation protocol (identical to stage 2, per level)
| Setting | Value |
|---|---|
| Evaluator | `mario_common.evaluate` on `baseline_ddqn.env.make_env(level=...)` (imported, unchanged) |
| Levels | **1-1 (base) and 1-2**; others only as an optional extra, never for any decision |
| Episodes | 10 per checkpoint × mode × level, cap 2,000 agent steps |
| Perturbation | eps 0.05 + "mixed" random start 0–30 steps |
| Eval seed | **1000** for every checkpoint and level (episode *i* sees the same perturbation everywhere) |
| DDQN policy | greedy argmax Q_online |
| PPO policy | **both** deterministic (`predict(deterministic=True)`, the stage-2 default) and seeded sampling (the stage-2 pilot showed deterministic eval under-rates PPO, decision 8): reported side by side |
| Which checkpoints | the **final** checkpoint of every stage-2 main run (3 seeds × 2 algorithms) and of every stage-3 configuration that is kept. Not the best 1-1 point (that would select on the evaluation) |
| Reference | random and always-right on both levels, same seed |

Metrics per checkpoint × mode × level: completion rate, max_x mean/median/max, share past 296 /
1000 / 2000, return, length, `distinct_episodes`. Generalization numbers (in `summary.json`
under `"generalization"`):
- **gap** = max_x_mean(1-1) − max_x_mean(1-2)
- **ratio** = max_x_mean(1-2) / max_x_mean(1-1)
- completion-rate gap, and `above_random` = max_x_mean(1-2) − random floor on 1-2.
Across seeds: report the three per-seed values, their mean and sample std, as in stage 2.

## 3. Code
`public/project/src/generalization/` (new package; it imports `baseline_ddqn`, `ppo_sb3` and
`mario_common` read-only):
- `loaders.py`: `load_ddqn(path, device)` rebuilds `MarioNet` from the checkpoint's own
  `state_dim`, `n_actions` and `fast_layers` (also inferred from the weight names, a mismatch
  raises); `load_ppo(path, device, deterministic, sample_seed)` loads the SB3 `.zip` (the
  `--fast-layers` extractor is restored from the saved policy_kwargs; a fused optimizer flag is
  dropped so a node-trained model loads on any device); `load_checkpoint` auto-detects `.pt` vs
  `.zip`, and a run folder resolves to its `checkpoint_final.*`. Sampled PPO uses its own numpy
  Generator re-seeded per episode from (eval seed, episode), so it is reproducible and never
  touches torch's global RNG.
- `evaluate_levels.py`: the CLI. Writes `eval_levels.csv` (one row per episode), `metrics.csv`
  (one aggregate row per checkpoint × mode × level, with gap / ratio / above_random; the listener
  rules ask every job for `metrics.csv`) and `summary.json` only under `--out` / `MARIO_OUT`, rewrites the summary after every evaluation, stops cleanly on
  a `STOP` file (status `stopped`, exit 0).
- Node entry file: `public/project/scripts/eval_generalization.py` (puts `src` on `sys.path`).
- Check: `python public/project/src/generalization/selfcheck.py` — builds a fresh DDQN checkpoint
  (standard and fast layers) and a 1-iteration PPO `.zip` in a temp folder, checks the loaders
  against the original models, runs the CLI on 1-1 and 1-2 twice (identical rows) and with a STOP
  file. Passed on the GTX 1080 PC on 2026-11-20 (≈ 9 s).

```
python public/project/scripts/eval_generalization.py --out {out} \
    --checkpoint <runs>/ddqn_default_1-1_s0 --checkpoint <runs>/ppo_default_1-1_s0 ... \
    --levels 1-1,1-2 --episodes 10 --eval-seed 1000 --eps 0.05 --start-mode mixed \
    --ppo-mode both --reference random,always_right
```

## 4. Cost
Evaluation only: about 100 agent steps/s on one env (stage 2). One checkpoint × mode × level is
10 episodes = 0.3k–20k steps, i.e. a few seconds up to ≈ 3 min. The full set (6 stage-2 runs →
9 policy modes, × 2 levels, + 2 references × 2 levels) is ≤ 22 evaluations, ≤ ≈ 1 h worst case,
typically minutes. Fits one job; runs on any machine (CPU is fine).

## 5. Exit criteria (from the roadmap)
- [x] Evaluator + self-check (this folder, `generalization/`).
- [x] Stage-2 main runs finished (their final checkpoints are the inputs). GTX 1080, 2026-11-21.
- [x] One `eval_generalization.py` run over every main configuration ([preliminary report](../../reports/stage-4-generalization/main-prelim-2026-11-21.md)) → `eval_levels.csv` +
      `metrics.csv` + `summary.json`; write-up in `public/reports/stage-4-generalization/`.
- [ ] Success/failure videos on 1-2 (kept off git, see ASSETS.md). Not implemented yet: a
      recorder needs `render_mode="rgb_array"` and a video writer; planned as a separate script.

## 6. Open points for the team
1. PPO eval mode for the headline number (deterministic vs sampled): same as stage-2 decision 8;
   this stage reports both until that is decided.
2. Whether to add one more level (1-3 overworld or 4-1) as a "same palette, new layout" control,
   which would separate the palette effect from the layout effect. Optional, cheap.
3. Videos: which episodes (proposal: episode 0 of the eval seed, plus the best and the worst
   1-2 episode per algorithm).
