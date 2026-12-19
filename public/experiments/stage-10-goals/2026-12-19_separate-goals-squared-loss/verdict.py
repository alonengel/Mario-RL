"""Judge the 15 separate-goals runs by the rule fixed before training (docs/internal/plan-2026-12-17-separate-goals.md).

  python -I goals_verdict.py <jobs dir of the score table> [out.json]

Main score = mean of 8 levels (1-1 and the 7 new ones), 30 games each. "Helps" = every run above every baseline run and a gap
above the baseline's SD; C2 must also beat R97, B must also beat K. The plan's words also fit "half 1-1, half new levels",
so that reading is printed next to it.
"""
import csv, json, pathlib, statistics as st, sys
jobs = pathlib.Path(sys.argv[1]); LV = ["1-1", "2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1"]
ARMS = {"base": "ddqn-grid-n3duel-b12", "R97": "ddqn-goals-gamma97-b12", "C1": "ddqn-goals-c1-b12", "C2": "ddqn-goals-c2-b12",
        "B": "ddqn-goals-danger-b12", "K": "ddqn-goals-random-b12",
        "M0": "ddqn-goals-mse-b12", "M1": "ddqn-goals-c1mse-b12"}
def games(g, s, lv):
    f = jobs / f"plain__{lv}__{g}_s{s}__greedy.csv"
    r = list(csv.DictReader(f.open(encoding="utf-8"))); assert len(r) == 30, (f, len(r)); return r
R = {}
for a, g in ARMS.items():
    R[a] = []
    for s in range(3):
        d = {lv: games(g, s, lv) for lv in LV}; m = {lv: st.mean(float(x["max_x"]) for x in d[lv]) for lv in LV}
        new = [x for lv in LV[1:] for x in d[lv]]; one = d["1-1"]; n7 = st.mean(m[lv] for lv in LV[1:])
        def share(rows, why): return sum(x["end_reason"] == why for x in rows) / len(rows)
        def avg(rows, k): return st.mean(float(x[k]) for x in rows if x[k] != "")
        R[a].append({"levels": m, "x11": m["1-1"], "new7": n7, "main": st.mean(m.values()), "half": (m["1-1"] + n7) / 2,
                     "flag11": share(one, "flag"), "ends11": {w: share(one, w) for w in {x["end_reason"] for x in one}},
                     "flag_new": share(new, "flag"), "stall11": avg(one, "stall_frac"), "stall_new": avg(new, "stall_frac"),
                     "len11": avg(one, "length"), "points11": avg(one, "score_gain"), "points_new": avg(new, "score_gain")})
def helps(a, b, k): # every run of a above every run of b, gap above b's SD
    x, y = [r[k] for r in R[a]], [r[k] for r in R[b]]; gap = st.mean(x) - st.mean(y)
    return {"gap": round(gap, 1), "sd": round(st.stdev(y), 1), "all_above": min(x) > max(y), "helps": min(x) > max(y) and gap > st.stdev(y)}
for k in ("x11", "new7", "main", "half", "flag11", "flag_new", "stall11", "stall_new", "len11", "points11", "points_new"):
    print(f"{k:10s}", "  ".join(f"{a} {st.mean(r[k] for r in R[a]):.3f} [{' '.join(f'{r[k]:.3f}' for r in R[a])}]" for a in R))
for a in R: print("ends on 1-1", a, [{k: round(v, 2) for k, v in r["ends11"].items()} for r in R[a]])
V = {k: {f"{a} vs {b}": helps(a, b, k) for a, b in (("C1", "base"), ("C2", "base"), ("C2", "R97"), ("B", "base"), ("B", "K"), ("R97", "base"), ("K", "base"),
                                                     ("M1", "M0"), ("M1", "base"), ("M0", "base"))}
     for k in ("main", "half", "x11", "new7")}
for k in V:
    print("\n" + k); [print("  ", n, v) for n, v in V[k].items()]
if len(sys.argv) > 2: pathlib.Path(sys.argv[2]).write_text(json.dumps({"runs": R, "verdict": V}, indent=1), encoding="utf-8")
