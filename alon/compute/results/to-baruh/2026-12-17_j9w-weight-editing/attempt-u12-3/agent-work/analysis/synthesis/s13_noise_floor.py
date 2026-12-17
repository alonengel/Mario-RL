"""Noise floor of work/scripts/edit_tools.effect (float16 cached features vs recorded Q) on the UNEDITED network."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from edit_tools import base, effect  # noqa: E402

out, *_ = effect(base(), 0, quiet=True)
print("unedited network:", out)
