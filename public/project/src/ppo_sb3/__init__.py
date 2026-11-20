"""Stage-2 PPO: Stable-Baselines3 PPO on the same env and the same CNN as the DDQN baseline.

What is shared with baseline_ddqn (imported, not copied), so the comparison is fair:
- env:  baseline_ddqn.env.make_env  (2 actions, frame skip 4, grayscale, 84x84, stack 4, uint8
        (4, 84, 84)); PPO runs n_envs copies of it in a SubprocVecEnv + VecMonitor
- net:  baseline_ddqn.net.build_cnn, the tutorial CNN, used up to its 512-unit ReLU as an SB3
        features extractor; SB3 adds the policy head (512 -> 2) and value head (512 -> 1)
- evaluation and run files: mario_common (evaluate, metrics.csv, summary.json, STOP file)

Modules:
    features  TutorialCNN: the tutorial CNN as an SB3 BaseFeaturesExtractor
    fast_cnn  FastTutorialCNN: the same function with Alon's BlockConv (AMD/ROCm speed-up)
    train     the command line: python -m ppo_sb3.train --out <dir> ...
              (node form, no -m: python public/project/scripts/train_ppo.py --out {out} ...)
    selftest  quick checks (equal outputs of the fast layers, image handling, a tiny run)
    plot      curve.png for a run folder (metrics.csv + eval.csv)

Settings follow public/stages/stage-2-dqn-vs-ppo/README.md (rl-zoo Atari-style PPO).
"""

__all__ = ["features", "fast_cnn", "train", "selftest", "plot"]
