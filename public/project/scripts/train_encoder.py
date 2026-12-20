"""Train the frozen state encoders (stage 7, B2) without `-m` or PYTHONPATH: calls state_encoder.train.main().

    python public/project/scripts/train_encoder.py --data <b2-data>/1-1 --out <b2-encoders> --probe <b2-data>/1-2
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from state_encoder.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
