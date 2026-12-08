"""Entry point for stage-2 PPO that needs no `-m` and no PYTHONPATH.

The compute node's job rules allow only `python <script.py> <args>` (no `-m`), and Python puts
the script's own folder on the import path, not the repo root. So this file adds
public/project/src to sys.path and calls ppo_sb3.train.main().

    python public/project/scripts/train_ppo.py --out {out} --seed 0
    python public/project/scripts/train_ppo.py --out {out} --seed 0 --fast-layers --fused-adam   (AMD node)

Windows starts SubprocVecEnv workers with "spawn": each worker re-imports this file as
__mp_main__. The sys.path line below runs there too (the workers need it to import
baseline_ddqn), and the `if __name__ == "__main__":` guard keeps them from starting training.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # before the game is imported; workers inherit the choice
    action_set.take_flag(sys.argv)

from ppo_sb3.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
