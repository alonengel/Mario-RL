"""Evaluate a few HAND-CHOSEN equal-weight feature sets (each feature divided by its SD over the scroll-column rows) as
landing detectors on SC-GND rows, overall and per episode half (even / odd episodes). Statistics only; the sets are
fixed in advance from the reversal probe (s11) and the AUC tables (s2), not searched.
  D1: direction group  c54(3,2) c15(3,2) c15(2,2) c54(2,2) c26(2,3)     (real>reversed in LAND/FG, < in UP)
  D2: D1 + c24(4,2)                                                     (+ sprite just above the ground line)
  S1: c24(4,2) alone
  S2: c24(4,2) - c63(4,2)                                                (same cell, c63 dips at LAND/FG)"""
import numpy as np
from ld_common import load, categories, positions, levels, auc1, HERE


def fidx(s):
    c = int(s[1:s.index("(")])
    r, k = map(int, s[s.index("(") + 1:s.index(")")].split(","))
    return c * 49 + r * 7 + k


SETS = {
    "S1": ["c24(4,2)"],
    "S2": ["c24(4,2)", "c63(4,2)-"],
    "D1": ["c54(3,2)", "c15(3,2)", "c15(2,2)", "c54(2,2)", "c26(2,3)"],
    "D2": ["c54(3,2)", "c15(3,2)", "c15(2,2)", "c54(2,2)", "c26(2,3)", "c24(4,2)"],
}
d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
sc = P["SC"]
base = sc & L["GND"]
ep = d["ep"]
halves = {"all": np.ones(len(ep), bool), "even": ep % 2 == 0, "odd": ep % 2 == 1}
lines = []


def out(s=""):
    lines.append(s)
    print(s)


for name, specs in SETS.items():
    v = np.zeros(len(ep))
    for s in specs:
        sign = -1.0 if s.endswith("-") else 1.0
        j = fidx(s.rstrip("-"))
        x = F[:, j].astype(np.float64)
        v += sign * x / x[sc].std()
    out(f"\n== {name}: {' '.join(specs)}")
    for hn, hm in halves.items():
        b = base & hm
        res = []
        for tn in ["LAND", "FG"]:
            T = v[C[tn] & b]
            res.append(f"{tn}>UP1-4 {auc1(T, v[C['UP1-4'] & b]):.2f} >UP5+ {auc1(T, v[C['UP5+'] & b]):.2f} "
                       f">G3+ {auc1(T, v[C['G3+'] & b]):.2f}")
        out(f"  {hn:4s}: " + " | ".join(res))
    nf = v[(C["UP1-4"] | C["G3+"]) & base]
    for q in (90, 95):
        th = np.percentile(nf, q)
        out(f"  fire @ p{q} of SC-GND UP1-4+G3+ ({th:.2f}): " + " ".join(
            f"{k}:{(v[C[k] & base] > th).mean():.2f}" for k in ["LAND", "FG", "G2", "DOWNmid", "UP1-4", "UP5+", "G3+"]))
    # by ascent index
    out("  fire @p95 by ascent decision k=1..4: " + " ".join(
        f"{k}:{(v[C['UP1-4'] & base & (d['uk'] == k)] > np.percentile(nf, 95)).mean():.2f}" for k in range(1, 5)))
(HERE / "s12_handsets.txt").write_text("\n".join(lines), encoding="utf-8")
