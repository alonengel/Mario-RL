"""Hidden units vs Mario's vertical state (state table), non-stuck rows (qmax > 20), reliable detection.
Finds units selective for descending (vs ascending and vs on-ground) and prints how their 9.weight columns
push A actions relative to the matching non-A action.
Usage: python work/analysis/enemies/vert_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base  # noqa: E402

np.set_printoptions(precision=3, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float32)
q = tr["q"]
ok = z["mario_reliable"] & (q.max(1) > 20)
desc = ok & z["descending"]
asc = ok & z["ascending"]
gnd = ok & z["on_ground"]
print("rows: desc", desc.sum(), "asc", asc.sum(), "ground", gnd.sum())
# A minus matched non-A pairs: (R+A+B - R+B), (R+A - R), (A - noop), (L+A - L), (L+A+B - L+B)
pairs = [(4, 3), (2, 1), (5, 0), (7, 6), (9, 8)]
Apush = np.stack([W9[a] - W9[b] for a, b in pairs])   # (5, 512)


def dprime(m1, m2):
    a, b = H[m1], H[m2]
    return (a.mean(0) - b.mean(0)) / np.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-6)


d_da = dprime(desc, asc)
d_dg = dprime(desc, gnd)
score = np.minimum(d_da, d_dg)
print("\nunits most selective for DESCENDING (min of d' vs ascending and vs ground):")
for u in np.argsort(-score)[:15]:
    print(f" unit {u:3d} d'(desc-asc) {d_da[u]:+.2f} d'(desc-gnd) {d_dg[u]:+.2f} | mean desc {H[desc,u].mean():6.2f} asc {H[asc,u].mean():6.2f} gnd {H[gnd,u].mean():6.2f}"
          f" | A-push (RAB-RB, RA-R, A-noop, LA-L, LAB-LB) {Apush[:, u]}")
d_ad = dprime(asc, desc)
d_ag = dprime(asc, gnd)
score2 = np.minimum(d_ad, d_ag)
print("\nunits most selective for ASCENDING:")
for u in np.argsort(-score2)[:10]:
    print(f" unit {u:3d} d'(asc-desc) {d_ad[u]:+.2f} d'(asc-gnd) {d_ag[u]:+.2f} | mean desc {H[desc,u].mean():6.2f} asc {H[asc,u].mean():6.2f} gnd {H[gnd,u].mean():6.2f}"
          f" | A-push {Apush[:, u]}")
# overall: how does the A preference in descent arise? mean contribution of units to (Q[R+A+B]-Q[R+B]) in desc vs asc
c_desc = H[desc].mean(0) * Apush[0]
c_asc = H[asc].mean(0) * Apush[0]
print("\nmean (Q[R+A+B]-Q[R+B]) in desc:", (H[desc] @ Apush[0] + (w['9.bias'][4] - w['9.bias'][3])).mean(),
      " asc:", (H[asc] @ Apush[0] + (w['9.bias'][4] - w['9.bias'][3])).mean(),
      " gnd:", (H[gnd] @ Apush[0] + (w['9.bias'][4] - w['9.bias'][3])).mean())
