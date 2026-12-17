import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3]
import importlib.util

spec = importlib.util.spec_from_file_location("my", str(Path(__file__).resolve().parent / "mario_y_lib.py"))
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, pic = t["episode"], t["step"], t["picture"]
e, s = int(sys.argv[1]), int(sys.argv[2])
i = np.flatnonzero((ep == e) & (step == s))[0]
p = pic[i]
SKY = 137
blk = p[62:71].astype(np.int16)
nonsky = np.abs(blk - SKY) > 4
uniform = (blk.max(0) - blk.min(0)) <= 3
print("nonsky all:", np.flatnonzero(nonsky.all(0)))
print("uniform:", np.flatnonzero(uniform))
print("body:", np.flatnonzero(nonsky.all(0) & uniform))
