import numpy as np, json, sys
np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = sys.argv[1] if len(sys.argv)>1 else "000"
t = dict(np.load(f"log/calls/{call}/trace.npz"))
r = json.load(open(f"log/calls/{call}/result.json"))
print({k:v.shape for k,v in t.items()})
print("score", r["score"], "median", r["median"], "finished", r["finished_level"])
ep = t["episode"]
for row in r["episodes"]:
    m = ep==row["episode"]
    acts = t["action"][m]; rnd = t["random"][m]; x = t["x_before"][m]
    print(row, "n_dec", m.sum(), "last x", x[-1], "last acts", acts[-12:].tolist(), "rnd", rnd[-12:].astype(int).tolist())
# action histogram (non-random)
nr = ~t["random"]
print("action hist (greedy):", np.bincount(t["action"][nr], minlength=12))
