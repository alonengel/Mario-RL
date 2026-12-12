import numpy as np, json, sys
np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = sys.argv[1] if len(sys.argv)>1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
res = json.load(open(f"log/calls/{call}/result.json"))
print("score", res["score"], "median", res["median"], "max", res["max"], "finished", res["finished_level"])
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
print("rows", ep.size, "jump frac", a.mean(), "random frac", r.mean())
for e in res["episodes"]:
    m = ep == e["episode"]
    xe = x[m]; qe = q[m]; ae = a[m]; re_ = r[m]
    print(f"--- ep {e['episode']} start {e['start_steps']} len {e['length']} max_x {e['max_x']} end {e['end']} final_x {xe[-1]}")
    n = 14
    print("   x   :", xe[-n:])
    print("   dq  :", (qe[-n:,1]-qe[-n:,0]))
    print("   q0  :", qe[-n:,0])
    print("   act :", ae[-n:], " rand:", re_[-n:].astype(int))
