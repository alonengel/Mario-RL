"""Step 2 = step 1 + re-arm A on landing in front of goomba 1: 9.weight[4,122] -= 0.18 (R+A+B penalty on unit 122)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from edit_util import ROOT, load, save

w = load(ROOT / "log" / "steps" / "01" / "network.npz")  # the logged step-1 network
w["9.weight"][4, 122] = np.float32(w["9.weight"][4, 122] - 0.18)
save(w, ROOT / "work" / "try2.npz")
