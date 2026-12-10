"""Entry point for stage 9 (decision models), no `-m` and no PYTHONPATH needed.

    python public/project/scripts/eval_decision_model.py --actions simple7 --decider laya --levels 1-1 --out <dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from action_set import take_flag  # noqa: E402

take_flag(sys.argv)  # before the game is imported

from decision_models.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
