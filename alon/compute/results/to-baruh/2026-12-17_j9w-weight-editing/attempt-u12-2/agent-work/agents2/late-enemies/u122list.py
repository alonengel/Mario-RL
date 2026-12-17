"""Where is unit 122 active (calls 0-2, exact rows) and what does the current network choose there?
Per region: count, greedy-action histogram, and the margin of L+A, A, R+A, R+A+B relative to the best action."""
import numpy as np

from common import CUR, NAMES, SHORT, load_net, qh, trace

w = load_net(CUR)
regions = [(0, 240), (240, 330), (330, 600), (600, 735), (735, 770), (770, 810), (810, 905), (905, 1400),
           (1400, 1600), (1600, 3200)]
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    a = q.argmax(1)
    act = h[:, 122] > 0
    x = t["x_before"]
    print(f"\n=== call {call}: unit 122 active in {act.sum()} of {len(x)} rows")
    for (x0, x1) in regions:
        m = act & (x >= x0) & (x < x1) & t["exact"]
        if m.sum() == 0:
            continue
        hist = np.bincount(a[m], minlength=12)
        top = ", ".join(f"{NAMES[k]}:{hist[k]}" for k in np.argsort(-hist)[:5] if hist[k])
        mq = q[m].max(1)
        mar = {n: np.median(q[m][:, k] - mq) for n, k in (("La", 7), ("a", 5), ("Ra", 2), ("Rab", 4), ("Rb", 3), ("n", 0))}
        eps = sorted(set(t["episode"][m].tolist()))
        print(f"  x {x0:4d}-{x1:4d}: n={m.sum():4d} h122 median {np.median(h[m, 122]):5.1f} max {h[m, 122].max():5.1f} | greedy {top}"
              f" | median margin " + " ".join(f"{k} {v:5.2f}" for k, v in mar.items()) + f" | eps {eps}")
