"""Out-of-sample check on call 001 (independent games; conv layers unchanged by the step-1 edit) of the fixed hand
sets S1, S2, D1, D2 (scales = SDs over call-000 scroll-column rows, so nothing is re-estimated on call 001), plus
category counts. Statistics only."""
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
d0 = load(hidden=False, call=0)
d1 = load(hidden=False, call=1)
sc0 = positions(d0)["SC"]
lines = []


def out(s=""):
    lines.append(s)
    print(s)


for dd, tag in ((d0, "call 000"), (d1, "call 001")):
    C = categories(dd)
    P = positions(dd)
    L = levels(dd)
    out(f"\n##### {tag}: SC-GND counts " + " ".join(f"{k}:{int((C[k] & P['SC'] & L['GND']).sum())}"
                                                  for k in ["LAND", "FG", "G2", "DOWNmid", "UP1-4", "UP5+", "G3+"]))
    base = P["SC"] & L["GND"]
    for name, specs in SETS.items():
        v = np.zeros(len(dd["R"]))
        for s in specs:
            sign = -1.0 if s.endswith("-") else 1.0
            j = fidx(s.rstrip("-"))
            sd = d0["F"][sc0, j].astype(np.float64).std()
            v += sign * dd["F"][:, j].astype(np.float64) / sd
        res = []
        for tn in ["LAND", "FG"]:
            T = v[C[tn] & base]
            res.append(f"{tn}>UP1-4 {auc1(T, v[C['UP1-4'] & base]):.2f} >UP5+ {auc1(T, v[C['UP5+'] & base]):.2f} "
                       f">G3+ {auc1(T, v[C['G3+'] & base]):.2f}")
        out(f"  {name}: " + " | ".join(res))
(HERE / "s17_call001_check.txt").write_text("\n".join(lines), encoding="utf-8")
