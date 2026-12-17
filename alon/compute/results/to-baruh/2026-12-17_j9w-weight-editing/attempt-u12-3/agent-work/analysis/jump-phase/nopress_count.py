"""Count GROUND->UP transitions without an A press, split by episode position and x."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
ph = lab["phase"]
ep, act, x = t["episode"], t["action"], t["x_before"]
_, _, pos = stack_index(t)
n = len(ph)
ks = [k for k in range(1, n - 1) if ep[k - 1] == ep[k] == ep[k + 1] and ph[k] == 0 and ph[k + 1] == 1
      and not (HAS_A[act[k]] and not HAS_A[act[k - 1]])]
ks = np.array(ks)
print("GROUND->UP without press:", len(ks))
print(" at episode position <= 8:", int((pos[ks] <= 8).sum()), " x < 100:", int((x[ks] < 100).sum()))
rest = ks[(pos[ks] > 8)]
print(" others:", " ".join(f"{ep[k]}:{pos[k]}:x{x[k]}" for k in rest))
