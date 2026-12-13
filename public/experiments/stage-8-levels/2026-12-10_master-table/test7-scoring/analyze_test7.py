"""Stage-8 test scoring: main score = mean over the 7 test levels of (max_x / random max_x), same buttons.
Reads every scored network under test7/ and master-table/, Laya under ../stage-9-decision/laya/.
Prints per-network rows, per-arm means (SD over networks), and the many-vs-one rule once 'one' networks exist.
Rerun any time; networks not scored yet are simply missing.

Record copy (2026-12-10): the original lives in runs/stage-8-levels/ and reads its own folder. Here it reads the
copied inputs in ./stage-8-levels (metrics.csv + summary.json per network) by default, or the folder given:
    python -I analyze_test7.py                                                   # the copied inputs
    python -I analyze_test7.py "A:/courses/reinforcement learning/project/runs/stage-8-levels"   # live runs"""
import csv, glob, json, os, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent / "stage-8-levels"
TEST = ["2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1"]

def ref(actions):
    return {r["level"]: float(r["max_x_mean"]) for r in csv.DictReader(open(R / "random-ref" / actions / "metrics.csv"))}

def actions_of(run_dir):
    s = json.load(open(run_dir / "summary.json"))
    return s.get("actions") if isinstance(s.get("actions"), str) else s.get("action_set") or json.dumps(s).split('"action_set": "')[1].split('"')[0]

rows = []  # (arm, network, mode, {level: max_x}, actions)
for d in sorted(glob.glob(str(R / "test7" / "*"))) + sorted(glob.glob(str(R / "master-table" / "ppo_g09*"))):
    d = Path(d)
    if not (d / "summary.json").exists():
        continue
    act = actions_of(d)
    by = {}
    for r in csv.DictReader(open(d / "metrics.csv")):
        if r["level"] in TEST:
            by.setdefault(r["policy_mode"], {})[r["level"]] = float(r["max_x_mean"])
    net = d.name
    arm = "b12" if "b12" in net else net.split("_")[0].replace("22", "").replace("ppo", "one-level PPO g0.9 (2 buttons)")
    for mode, lv in by.items():
        if len(lv) < len(TEST):
            print(f"(skipping {net} {mode}: {len(lv)}/7 levels so far)"); continue
        rows.append((arm, net, mode, lv, act))
lay = {}
for L in TEST:
    f = R.parent / "stage-9-decision" / "laya" / L / "summary.json"
    if f.exists():
        lay[L] = json.load(open(f))["levels"][L]["max_x_mean"]
if lay:
    rows.append(("decision model (Laya)", "laya", "decision", lay, "simple7"))

def score(lv, rf, skip=()):
    xs = [lv[L] / rf[L] for L in TEST if L in lv and L not in skip]
    return sum(xs) / len(xs) if len(xs) == len([L for L in TEST if L not in skip]) else None

refs = {a: ref(a) for a in ("simple7", "complex12", "right2")}
print(f"{'arm':34} {'network':16} {'mode':13} {'score':>6} {'no 6-4':>7}  " + " ".join(f"{L:>5}" for L in TEST))
arms = {}
for arm, net, mode, lv, act in rows:
    rf = refs.get(act)
    if rf is None:   # 2-button networks: no 2-button random reference on the test levels yet
        print(f"{arm:34} {net:16} {mode:13}   (no right2 random reference) " + " ".join(f"{lv.get(L, 0):5.0f}" for L in TEST)); continue
    s, s6 = score(lv, rf), score(lv, rf, ("6-4",))
    print(f"{arm:34} {net:16} {mode:13} {s if s else float('nan'):6.3f} {s6 if s6 else float('nan'):7.3f}  " + " ".join(f"{lv[L]/rf[L]:5.2f}" if L in lv else "    ?" for L in TEST))
    if s is not None:
        arms.setdefault((arm, mode), []).append(s)
print("\nper arm (mean, SD over networks, n):")
for (arm, mode), xs in sorted(arms.items()):
    print(f"  {arm:34} {mode:13} {st.mean(xs):.3f}  sd {st.stdev(xs) if len(xs) > 1 else float('nan'):.3f}  n={len(xs)}")
m, o = arms.get(("many", "deterministic")), arms.get(("one", "deterministic"))
if m and o and len(o) > 1:
    rule = min(m) > max(o) and st.mean(m) - st.mean(o) > st.stdev(o)
    print(f"\nmany vs one (deterministic): every many above every one: {min(m) > max(o)}; mean gap {st.mean(m)-st.mean(o):.3f} vs one SD {st.stdev(o):.3f} -> {'MANY WINS' if rule else 'not shown'}")
else:
    print("\nmany vs one: waiting for the 'one' networks (Alon's J8)")
