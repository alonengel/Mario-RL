import numpy as np, json
t = np.load("log/calls/000/trace.npz")
for k in t.files: print(k, t[k].shape, t[k].dtype)
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
np.set_printoptions(precision=2, suppress=True, linewidth=220)
print("action histogram (non-random):", np.bincount(a[~r], minlength=12))
print("action histogram (random):", np.bincount(a[r], minlength=12))
res = json.load(open("log/calls/000/result.json"))
for e in range(30):
    m = ep == e
    aa = a[m]; xx = x[m]; rr = r[m]
    row = res["episodes"][e]
    print(f"ep {e:2d} start_steps {row['start_steps']:2d} len {row['length']:4d} max_x {row['max_x']:4d} {row['end']:10s} last x {xx[-12:]} last a {aa[-12:]} rnd {rr[-12:].astype(int)}")
