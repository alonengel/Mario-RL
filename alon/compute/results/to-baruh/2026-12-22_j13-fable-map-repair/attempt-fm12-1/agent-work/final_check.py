import numpy as np, json
w0 = dict(np.load("base.npz")); w = dict(np.load("log/steps/07/network.npz"))
ACT = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
for k in w0:
    idx = np.argwhere(w[k] != w0[k])
    if len(idx): print(k, "changed entries:", len(idx))
    for i in idx:
        print(f"   {k}[{ACT[i[0]]} ({i[0]}), unit {i[1]}]: {w0[k][tuple(i)]:+.4f} -> {w[k][tuple(i)]:+.4f}")
for s in range(1, 8):
    r = json.load(open(f"log/steps/{s:02d}/record.json")); print("step", s, "score", r["score"], "edit size", {k: v["changed"] for k, v in r["edit_size"].items()})
