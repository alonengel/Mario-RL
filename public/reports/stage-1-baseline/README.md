# Stage 1 reports: baseline (PyTorch Mario DDQN tutorial)

| File | What it is |
|---|---|
| [tutorial-explainer.html](tutorial-explainer.html) | Visual, high-level explainer of the tutorial and our port. Open it in a browser. |
| [pytorch-tutorial-reference.md](pytorch-tutorial-reference.md) | Full reference: their setup, network and parameter count, every hyperparameter, their printed numbers verbatim, caveats, and the porting table |
| [smoke-run-2026-11-19.md](smoke-run-2026-11-19.md) | First pipeline check of our port on the GTX 1080 (a few hundred steps, no real training) |
| [baselines-and-pilot.md](baselines-and-pilot.md) | The floor (Random, Always-Right, Always-Right+Jump on 1-1) and the first 100k-step DDQN pilot vs that floor; the epsilon-schedule decision, throughput/RAM, recommendations for stage 2 |

Key takeaways:
- The tutorial's printed run never trains. It stops at 7,554 steps, below the 10,000-step burn-in.
- gym-super-mario-bros 9.x changed the reward, so their reward numbers are not comparable to ours.
  We judge agents by x-progress and level completion.
- The tutorial's ε schedule needs about 9.2M agent steps to reach 0.1. We must choose our own
  schedule for runs of 0.5–1M steps (an open decision for stage 2). The pilot used ε → 0.1 at 80k.
- The floor on 1-1: Random reaches a mean max_x of about 660 (3 seeds, 90 episodes); Always-Right
  and Always-Right+Jump die at the first Goomba (x = 296). Nothing completes the level.
- The 100k-step DDQN pilot (1 seed) beats Always-Right clearly and Random only weakly (last 100
  episodes: mean max_x 833), and not significantly against its own pre-learning burn-in. A working
  pipeline, not yet a learning result.
- Episodes end at the first death (single-stage envs in 9.1.0 terminate on `_is_dying`).

How to run the baseline: [../../stages/stage-1-baseline/RUN.md](../../stages/stage-1-baseline/RUN.md).
