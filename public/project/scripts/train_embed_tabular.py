"""Entry point for B5 (embed_tabular/train.py) that needs no -m and no PYTHONPATH. See that module's docstring."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from embed_tabular.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
