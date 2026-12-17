"""Check the saved candidate files with the exact forward() on the key pit rows of call 001 (no game play)."""
import numpy as np

from p5_groups import at
from pitcommon import HERE, NAMES, SHORT, load_trace, load_weights, run_forward

t, _ = load_trace(1)
keys = [(1, 8, 1081), (1, 8, 1091), (1, 16, 1082), (1, 16, 1093), (1, 18, 1085), (1, 18, 1096), (1, 6, 1085),
        (1, 6, 1096), (1, 7, 1039), (1, 7, 1050), (1, 3, 1010), (1, 9, 1000)]
rows = [at(*k)[1] for k in keys]
for name in ("try1", "cand_P1_edgepress.npz", "cand_P2_runin.npz", "cand_P1P2.npz"):
    w = load_weights(HERE.parents[1] / "try1.npz") if name == "try1" else load_weights(HERE / name)
    r, q, h = run_forward(w, t, rows)
    print(f"{name:22s} " + " ".join(f"e{k[1]}x{k[2]}:{SHORT[NAMES[int(a)]]}" for k, a in zip(keys, q.argmax(1))))
