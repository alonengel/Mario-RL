"""Stage-1 baseline: the PyTorch Mario Double-DQN tutorial, ported to the team's pinned stack.

Source: https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
(pytorch/tutorials, intermediate_source/mario_rl_tutorial.py).

What changed against the tutorial, and why:
- gym-super-mario-bros 9.1.0 / Gymnasium 1.x API (5-tuple step, reset(seed=...)).
- Gymnasium's grayscale function (computed bit-identically by env.LumaGrayscaleObservation, a
  lookup table) and FrameStackObservation; the default resize is a small torch wrapper (chosen when
  opencv was missing on the GTX 1080 venv; it is installed in mario-cu126 now, but torch stays the
  default so existing runs keep their pixels). --resize-backend cv2 (gymnasium ResizeObservation,
  INTER_AREA) is a separate, labelled config with slightly different pixels.
- A plain numpy replay buffer instead of torchrl/tensordict (no extra dependencies).
- Observations stay uint8 until they reach the network (the tutorial stores floats in [0, 1]).
- Everything is written under one output folder (Alon's listener rules), with metrics.csv,
  summary.json, a final checkpoint, and a STOP file that ends the run cleanly.

Modules:
    env    make_env(): the Mario env plus the tutorial's wrappers
    net    MarioNet: the tutorial CNN (online + frozen target), optional AMD-friendly BlockConv
    agent  DDQNAgent + ReplayBuffer: the tutorial's agent, every hyperparameter overridable
    train  the command line: python -m baseline_ddqn.train --out <dir> ...
    baselines           random / always_right / always_right_jump policies (the stage-1 floor)
    evaluate_baselines  python -m baseline_ddqn.evaluate_baselines --out <dir> ...
"""

__all__ = ["env", "net", "agent", "train", "baselines", "evaluate_baselines"]
