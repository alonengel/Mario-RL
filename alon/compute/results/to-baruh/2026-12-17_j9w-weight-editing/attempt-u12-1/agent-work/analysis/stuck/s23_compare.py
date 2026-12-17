"""Compact comparison of candidate edits (offline replay on call 0; exact for 9.* edits given exact cached H).
Usage: python work/analysis/stuck/s23_compare.py CAND [CAND ...]
Columns per situation: % of rows whose greedy action changes / % of rows whose new greedy is a RIGHT action
(R, R+A, R+B, R+A+B) / % whose new greedy is a LEFT action. Plus:
  A->rel : rows where the base greedy held A and the new one does not (can cut a jump) - all rows
  rel->A : rows where the base greedy released A after an A decision (a release) and the new one holds A
           (suppressed releases), counted in rows with q>=2 near pipes and overall
  nonstuck chg : changed rows in non-stuck situations (APP_P2/3/4, NORMAL)"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, qnew, base, HOLDS_A, HOLDS_R, HOLDS_L  # noqa: E402
from cands import CANDS  # noqa: E402

D = load(0)
lab, z, Q0 = D["lab"], D["z"], D["Q"]
g0 = Q0.argmax(1)
sits = ["P2TOP", "GAP23", "P3BASE", "EDGE812", "P4BASE", "GAP12", "APP_P2", "APP_P3", "APP_P4", "NORMAL"]
rel0 = (~HOLDS_A[g0]) & (z["a_held_prev"] == 1)
print("base right/left % per situation: " + " ".join(f"{s}:{100*HOLDS_R[g0[lab==s]].mean():.0f}/{100*HOLDS_L[g0[lab==s]].mean():.0f}" for s in sits))
for name in sys.argv[1:]:
    w = CANDS[name]({k: v.copy() for k, v in base().items()})
    Qn = qnew(w["9.weight"], w["9.bias"], D["H"])
    g1 = Qn.argmax(1)
    ch = g0 != g1
    cells = []
    for s in sits:
        m = lab == s
        cells.append(f"{s}:{100*ch[m].mean():.0f}/{100*HOLDS_R[g1[m]].mean():.0f}/{100*HOLDS_L[g1[m]].mean():.0f}")
    a2r = int((ch & HOLDS_A[g0] & ~HOLDS_A[g1]).sum())
    supp = ch & rel0 & HOLDS_A[g1]
    nonstuck = int((ch & np.isin(lab, ["APP_P2", "APP_P3", "APP_P4", "NORMAL"])).sum())
    print(f"=== {name}: changed {ch.sum()} | A->rel {a2r} | suppressed releases {int(supp.sum())} "
          f"(of {int(rel0.sum())} base releases; outside P2TOP/EDGE812 traps: {int((supp & ~np.isin(lab, ['P2TOP','EDGE812'])).sum())}) | nonstuck chg {nonstuck}")
    print("    chg%/right%/left%: " + " ".join(cells))
