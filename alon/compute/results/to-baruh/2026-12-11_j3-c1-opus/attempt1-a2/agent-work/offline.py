# Offline check of an edited network on recorded states of a call: where would decisions change?
import numpy as np, sys, json
def evaluate(wpath, call="000", show=True, maxlist=40):
    w = dict(np.load(wpath)); t = dict(np.load(f"log/calls/{call}/trace.npz"))
    z = np.load(f"work/feats_{call}.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32)
    h = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = h @ w["9.weight"].T + w["9.bias"]
    dq_new = q[:, 1] - q[:, 0]
    qo = t["q"][idx]; dq_old = qo[:, 1] - qo[:, 0]
    rnd = t["random"][idx]; x = t["x_before"][idx]; ep = t["episode"][idx]; st = t["step"][idx]
    a_old = (dq_old > 0).astype(int); a_new = (dq_new > 0).astype(int)
    flip = (a_old != a_new) & ~rnd
    print(f"decisions with stacks: {len(idx)}; non-random flips: {flip.sum()} ({flip.mean()*100:.1f}%)")
    first = {}
    for i in np.flatnonzero(flip):
        if ep[i] not in first: first[ep[i]] = i
    if show:
        print("first flip per episode:")
        for e in sorted(first):
            i = first[e]
            print(f"  ep {e:2d} step {st[i]:4d} x {x[i]:5d}: old dq {dq_old[i]:+.2f} -> new {dq_new[i]:+.2f}  (action {a_old[i]}->{a_new[i]})")
    return dq_old, dq_new, idx, flip

if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "000")
