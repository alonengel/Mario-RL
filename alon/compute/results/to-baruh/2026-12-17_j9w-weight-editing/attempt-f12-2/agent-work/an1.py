import numpy as np, json, sys
call = sys.argv[1] if len(sys.argv)>1 else "000"
np.set_printoptions(precision=2, suppress=True, linewidth=220)
r = json.load(open(f"log/calls/{call}/result.json"))
print("score", r["score"], "median", r["median"], "max", r["max"], "finished", r["finished_level"])
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("rows", len(ep))
print("action hist (all):", np.bincount(a, minlength=12))
print("action hist (greedy):", np.bincount(a[~rnd], minlength=12))
for e in r["episodes"]:
    m = ep == e["episode"]
    xs = x[m]; acts = a[m]
    print(f"ep {e['episode']:2d} start {e['start_steps']:2d} len {e['length']:4d} max_x {e['max_x']:4d} end {e['end']:10s} last_x {xs[-1]:4d} last acts {acts[-12:]} rnd {rnd[m][-12:].astype(int)}")
