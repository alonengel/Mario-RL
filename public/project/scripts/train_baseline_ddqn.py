"""Entry point for the stage-1 DDQN baseline that needs no `-m` and no PYTHONPATH.

The compute node's job rules allow only `python <script.py> <args>` (no `-m`), and Python puts
the script's own folder on the import path, not the repo root. So this file adds
public/project/src to sys.path and calls baseline_ddqn.train.main().

    python public/project/scripts/train_baseline_ddqn.py --out {out} --episodes 2 --max-steps-per-episode 300 --burnin 100

Stage-2 main run (linear epsilon, periodic diverse evaluation; see baseline_ddqn/train.py):
    python public/project/scripts/train_baseline_ddqn.py --out {out} --seed 0 --total-steps 1000000
        --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10
        --save-at-eval --fast-layers --fused-adam
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from baseline_ddqn.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
