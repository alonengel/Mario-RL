"""Entry point for the stage-1 baselines evaluation that needs no `-m` and no PYTHONPATH.

The compute node's job rules allow only `python <script.py> <args>` (no `-m`), and Python puts
the script's own folder on the import path, not the repo root. So this file adds
public/project/src to sys.path and calls baseline_ddqn.evaluate_baselines.main().

    python public/project/scripts/eval_baselines.py --out {out} --policy all --episodes 30 --seed 0
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_ddqn.evaluate_baselines import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
