"""Is there a unit for 'coming down close to the ground' (late descent) that is silent while rising?
Rows of calls 000+001 (exact hidden), recorded Qmax > 5 (not the stuck regime), feet row from loc/lab files.
  LATE-DOWN: phase DOWN with feet row >= 58 (within ~14 picture rows of the ground or of a pipe top)
  EARLY-UP : phase UP with feet row >= 58 (first decisions of a jump)
  ALL-UP   : any UP row
  GROUND   : standing rows
Per unit: means, fraction > 1, AUC(LATE-DOWN vs EARLY-UP) and AUC(LATE-DOWN vs ALL-UP); separately inside the pipe zone
(x 560-920) and everywhere. Also the same for the base-arrival rows (x >= 700, DOWN) vs base-jump rising rows."""
import numpy as np

from p3c import HERE, load_trace, exact_hidden
from p3c import auc


def run():
    H, X, PH, F, QM = [], [], [], [], []
    for call in (0, 1):
        t, _ = load_trace(call)
        rows, h, q = exact_hidden(call)
        P = np.load(HERE / f"lab_{call:03d}.npz")
        H.append(h)
        X.append(t["x_before"][rows])
        PH.append(P["phase"][rows])
        F.append(P["f"][rows])
        QM.append(q.max(1))
    H = np.concatenate(H).astype(np.float64)
    X, PH, F, QM = map(np.concatenate, (X, PH, F, QM))
    act = QM > 5
    for zname, zone in (("zone x560-920", (X >= 560) & (X <= 920)), ("all x", X >= 0)):
        ld = act & zone & (PH == 2) & (F >= 58)
        eu = act & zone & (PH == 1) & (F >= 58)
        au = act & zone & (PH == 1)
        gr = act & zone & (PH == 0)
        print(f"\n=== {zname}: LATE-DOWN {ld.sum()}  EARLY-UP {eu.sum()}  ALL-UP {au.sum()}  GROUND {gr.sum()}")
        res = []
        for u in np.flatnonzero(H[ld | eu | au].mean(0) > 0.5):
            res.append((auc(H[ld, u], H[eu, u]), auc(H[ld, u], H[au, u]), u))
        res.sort(reverse=True)
        for a1, a2, u in res[:10] + res[-4:]:
            print(f"  u{u:<4d} LD {H[ld, u].mean():5.1f}/{(H[ld, u] > 1).mean():.2f}  EU {H[eu, u].mean():5.1f}/{(H[eu, u] > 1).mean():.2f}  "
                  f"AU {H[au, u].mean():5.1f}  G {H[gr, u].mean():5.1f}/{(H[gr, u] > 1).mean():.2f}  AUC LD>EU {a1:.2f}  LD>AU {a2:.2f}")


if __name__ == "__main__":
    run()
