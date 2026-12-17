"""Unit 37 (and companions) along x in calls 000+001: fine x-profile (all rows with Qmax > 20), split by phase
(ground / air), and the actions chosen where u37 is large."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace

U = [37, 137, 447, 70, 339, 421, 298, 510]
H, X, QM, PH, ACT = [], [], [], [], []
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, q = exact_hidden(1)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    H.append(h[:, U]); X.append(t["x_before"][rows]); QM.append(q.max(1)); PH.append(ph[rows]); ACT.append(t["action"][rows])
H = np.concatenate(H); X = np.concatenate(X); QM = np.concatenate(QM); PH = np.concatenate(PH); ACT = np.concatenate(ACT)
m = QM > 20
print("mean activation by x bin (Qmax > 20), ground rows | air rows; units", U)
for a in range(0, 1600, 25):
    s = m & (X >= a) & (X < a + 25)
    g, ai = s & (PH == 0), s & np.isin(PH, (1, 2, 3))
    if s.sum() < 4:
        continue
    print(f"{a:4d} n{int(g.sum()):4d}/{int(ai.sum()):4d} | G " + " ".join(f"{H[g, k].mean() if g.any() else 0:5.1f}" for k in range(len(U)))
          + " | air " + " ".join(f"{H[ai, k].mean() if ai.any() else 0:5.1f}" for k in range(len(U))))
k = U.index(37)
big = m & (H[:, k] > 12)
print("\nrows with u37 > 12 (Qmax > 20):", int(big.sum()), " x range histogram:",
      {f"{a}": int((big & (X >= a) & (X < a + 100)).sum()) for a in range(0, 1600, 100) if (big & (X >= a) & (X < a + 100)).sum()})
print("actions there:", {SHORT[a]: int((ACT[big] == a).sum()) for a in range(12) if (ACT[big] == a).sum()})
