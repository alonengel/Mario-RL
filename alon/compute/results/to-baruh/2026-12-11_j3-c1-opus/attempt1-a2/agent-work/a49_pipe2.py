import numpy as np, json
call = "004"
t = dict(np.load(f"log/calls/{call}/trace.npz")); r = json.load(open(f"log/calls/{call}/result.json"))
feet = np.load(f"work/feet_{call}.npy"); E = np.load(f"work/enemy_{call}.npy")
ep = t["episode"]; x = t["x_before"]; a = t["action"]; rnd = t["random"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
for e in range(30):
    m = (ep == e) & (x >= 600) & (x <= 720)
    if m.sum() < 3: continue
    mx = r["episodes"][e]["max_x"]
    idx = np.flatnonzero(m)
    s = " ".join(f"{x[i]}{('R' if rnd[i] else '')}{'^' if a[i] else '_'}{'' if np.isnan(feet[i]) else int(feet[i])}" + (f"E{int(E[i])}" if not np.isnan(E[i]) and E[i] < 70 else "") for i in idx)
    print(f"ep{e:2d} {'DIED' if mx < 720 else 'pass'}: {s}")
