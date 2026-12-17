"""Which entries differ between base, try1, try2 and try3 (sanity check of the edit list)."""
import numpy as np
from farlib import base, step

nets = {"base": base(), "try1": step(1), "try2": step(2), "try3": step(3)}
names = list(nets)
for a, b in zip(names[:-1], names[1:]):
    print(f"--- {a} -> {b}")
    for k in nets[a]:
        d = nets[a][k] != nets[b][k]
        if d.any():
            if d.ndim == 2:
                rr, cc = np.nonzero(d)
                ur = np.unique(rr)
                uc = np.unique(cc)
                print(f"  {k}: {d.sum()} entries; rows {ur.tolist()[:20]}{'...' if len(ur) > 20 else ''}; "
                      f"cols {uc.tolist()[:20]}{'...' if len(uc) > 20 else ''}")
                if k == "9.weight" and d.sum() < 40:
                    for r_, c_ in zip(rr, cc):
                        print(f"     9.weight[{r_},{c_}]: {nets[a][k][r_, c_]:+.4f} -> {nets[b][k][r_, c_]:+.4f}")
            else:
                idx = np.flatnonzero(d)
                print(f"  {k}: {d.sum()} entries {idx.tolist()}: "
                      + ", ".join(f"{nets[a][k][i]:+.3f}->{nets[b][k][i]:+.3f}" for i in idx))
w3 = nets["try3"]
for u in (0, 1, 2, 4, 7, 10, 8, 9, 11):
    col = w3["9.weight"][:, u]
    print(f"unit {u}: 7.bias {w3['7.bias'][u]:+.3f}, row L2 {np.linalg.norm(w3['7.weight'][u]):.2f}, "
          f"9.weight col: " + " ".join(f"{v:+.3f}" for v in col))
