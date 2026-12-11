import numpy as np, json, sys
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = dict(np.load(f"log/calls/{call}/trace.npz"))
r = json.load(open(f"log/calls/{call}/result.json"))
for k, v in t.items():
    print(k, v.shape, v.dtype)
print("score", r["score"], "median", r["median"], "finished", r["finished_level"])
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; rnd = t["random"]
dq = q[:, 1] - q[:, 0]
for e in r["episodes"]:
    m = ep == e["episode"]
    idx = np.flatnonzero(m)
    print(f"ep {e['episode']:2d} start {e['start_steps']:2d} len {e['length']:4d} max_x {e['max_x']:4d} end {e['end']:10s} "
          f"last_x {x[idx[-1]]:4d} #rand {rnd[m].sum():3d} jumpfrac {a[m].mean():.2f}")
