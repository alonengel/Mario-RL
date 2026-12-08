"""Entry point for stage-4 generalization evaluation that needs no `-m` and no PYTHONPATH.

The compute node's job rules allow only `python <script.py> <args>`, and Python puts the script's
own folder on the import path, not public/project/src. So this file adds src to sys.path and calls
generalization.evaluate_levels.main(). PPO.load also needs src on the path (the features
extractor class is pickled by reference to ppo_sb3.features).

    python public/project/scripts/eval_generalization.py --out {out} \
        --checkpoint <run>/checkpoint_final.pt --checkpoint <run>/checkpoint_final.zip \
        --levels 1-1,1-2 --episodes 10 --eval-seed 1000 --ppo-mode both --reference random

No worker processes are started, so no spawn guard is needed beyond the usual __main__ check.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # before the game is imported; workers inherit the choice
    action_set.take_flag(sys.argv)

from generalization.evaluate_levels import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
