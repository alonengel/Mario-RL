"""Entry point for the stage-7 cell solver that needs no `-m` and no PYTHONPATH (see cell_solver/train.py).

    python public/project/scripts/train_cell_solver.py --out {out} --cells medium --seed 0 --resume

The defaults are the full protocol (1,000,000 steps). CPU only, 1 core.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from cell_solver.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
