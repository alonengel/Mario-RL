"""Fresh seeds of M0 and M1, judged by the rule fixed before training (plan-2026-12-17-separate-goals.md, last section).

  python -I goals_fresh_verdict.py <jobs dir of the score table> [out.json]
"""
import csv, itertools, json, pathlib, statistics as st, sys
jobs = pathlib.Path(sys.argv[1]); LV = ["1-1", "2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1"]
G = {"M0": "ddqn-goals-mse-b12", "M1": "ddqn-goals-c1mse-b12"}
def run(g, s):
    d = {}
    for lv in LV:
        r = list(csv.DictReader((jobs / f"plain__{lv}__{g}_s{s}__greedy.csv").open(encoding="utf-8"))); assert len(r) == 30, (g, s, lv)
        d[lv] = r
    m = {lv: st.mean(float(x["max_x"]) for x in d[lv]) for lv in LV}
    return {"seed": s, "main": st.mean(m.values()), "x11": m["1-1"], "new7": st.mean(m[l] for l in LV[1:]),
            "flag11": sum(x["end_reason"] == "flag" for x in d["1-1"]) / 30, "levels": m}
def perm(a, b): # exact, one-sided: share of the splits with a gap at least as large
    z = a + b; t = sum(a); n = 0; k = 0
    for c in itertools.combinations(range(len(z)), len(a)):
        n += 1; k += sum(z[i] for i in c) >= t - 1e-9
    return k / n
R = {a: [run(g, s) for s in range(8)] for a, g in G.items()}; out = {}
for name, seeds in (("fresh 3-7 (decides)", range(3, 8)), ("all 0-7", range(8))):
    for k in ("main", "x11", "new7", "flag11"):
        a, b = [R["M1"][s][k] for s in seeds], [R["M0"][s][k] for s in seeds]
        gap = st.mean(a) - st.mean(b); se = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** .5
        out[f"{name} {k}"] = r = {"M1": st.mean(a), "M0": st.mean(b), "gap": gap, "se": se, "p_one_sided": perm(a, b)}
        print(f"{name:20s} {k:7s}", "  ".join(f"{n} {v:.3f}" for n, v in r.items()), "| M1", [round(x, 2) for x in a], "M0", [round(x, 2) for x in b])
d = out["fresh 3-7 (decides) main"]; print("\nVERDICT:", "HELPS" if d["gap"] > 0 and d["p_one_sided"] <= .05 else "NOT SHOWN")
if len(sys.argv) > 2: pathlib.Path(sys.argv[2]).write_text(json.dumps({"runs": R, "tests": out}, indent=1), encoding="utf-8")
