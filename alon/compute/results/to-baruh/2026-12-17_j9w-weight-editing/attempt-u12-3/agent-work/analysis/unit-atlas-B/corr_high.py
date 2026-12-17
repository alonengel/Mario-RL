"""Pairwise correlation of the HIGH-run units (all rows and HIGH rows only)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import numpy as np  # noqa: E402

from common import load_trace  # noqa: E402

U = [313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37]
t, _ = load_trace(0)
H = t["hidden"].astype(np.float32)
high = t["q"].max(1) > 50
for name, m in [("all rows", np.ones(len(H), bool)), ("HIGH rows", high)]:
    C = np.corrcoef(H[m][:, U].T)
    print(name)
    print("      " + " ".join(f"{u:5d}" for u in U))
    for i, u in enumerate(U):
        print(f"{u:5d} " + " ".join(f"{C[i, j]:5.2f}" for j in range(len(U))))
    iu = np.triu_indices(6, 1)
    sub = C[:6, :6][iu]
    print("first six (313..132) pairwise r range:", sub.min().round(2), sub.max().round(2))
