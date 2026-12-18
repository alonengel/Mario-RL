"""Pre-activation sum sigma = pre349 + pre322 (what a threshold unit would see) versus the activations,
for the last decisions of each episode and for all states by band.  a25 CALL"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, episodes, ACT

call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
idx, st = stacks(tr)
f = feats(w, st).astype(np.float64)
p349 = f @ W7[349] + b7[349]
p322 = f @ W7[322] + b7[322]
sig = p349 + p322
np.save(f"work/sigma_call{call}.npy", sig)
np.save(f"work/sigma_idx_call{call}.npy", idx)
x, a, ep, rnd = tr["x_before"][idx].astype(int), tr["action"][idx], tr["episode"][idx], tr["random"][idx]
q = tr["q"][idx].astype(np.float64)
print("sigma quantiles over all states:", np.quantile(sig, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]))
A = [2, 4, 5, 7, 9]
best = q.argmax(1)
mA = q[:, A].max(1) - q[:, [0, 1, 3, 6, 8, 10, 11]].max(1)
print("sigma band: n, fraction greedy holds A, A-margin quantiles (25,50,75,90,max), x histogram (<400,<600,<730,<900,<1150,more)")
for lo, hi in ((-500, -40), (-40, -20), (-20, -10), (-10, 0), (0, 3), (3, 6), (6, 9), (9, 12.5), (12.5, 16), (16, 20), (20, 30), (30, 42), (42, 100)):
    m = (sig >= lo) & (sig < hi)
    if m.sum():
        print(f"  [{lo:6.1f},{hi:6.1f}): n={m.sum():5d} A {np.isin(best[m], A).mean():.2f}  margin {np.round(np.quantile(mA[m], [.25, .5, .75, .9, 1.0]), 1)}  x {np.histogram(x[m], bins=[0, 400, 600, 730, 900, 1150, 5000])[0]}")
print("\nlast 12 decisions per episode: x:action:sigma")
for r in res["episodes"]:
    k = np.flatnonzero(ep == r["episode"])[-12:]
    if r["max_x"] < 600:
        continue
    print(f"ep {r['episode']:2d} {r['max_x']:4d} " + " ".join(f"{x[i]}:{ACT[a[i]]}{'*' if rnd[i] else ''}:{sig[i]:.0f}" for i in k))
