"""Every recorded pipe-4 approach (calls 0-2, unique trajectories): actions from x>=805 until x>=905 (passed) or the end,
time spent at the face (x 895-899), how the escape happened, and Q margins (current network) of a release action."""
import numpy as np

from common import CUR, HAS_A, SHORT, load_net, qh, rows_of, trace

ENC = {0: [2, 5, 9, 12, 17, 20, 21, 24, 26], 1: [2, 3, 4, 10, 18, 20, 22, 26, 28], 2: [7, 8, 11, 20, 26]}
w = load_net(CUR)
for call, eps in ENC.items():
    t = trace(call)
    for e in eps:
        rows = rows_of(t, e)
        x = t["x_before"][rows]
        k0 = np.flatnonzero(x >= 805)
        if len(k0) == 0:
            continue
        k0 = k0[0]
        k1 = np.flatnonzero(x[k0:] >= 905)
        k1 = k0 + k1[0] if len(k1) else len(rows) - 1
        sel = rows[k0:k1 + 1]
        q, h, z = qh(w, t["feat"][sel])
        face = ((x[k0:k1 + 1] >= 895) & (x[k0:k1 + 1] <= 899)).sum()
        acts = t["action"][sel]
        s = " ".join(f"{x[k0 + j]}{SHORT[acts[j]]}{'*' if t['random'][sel[j]] else ''}" for j in range(len(sel)) if j < 60)
        res = t["res"]["episodes"][e]
        print(f"c{call} e{e:2d} (max {res['max_x']}) steps {t['step'][sel[0]]}-{t['step'][sel[-1]]} at-face {face}: {s}")
        # margin of the best non-A action vs max, on the approach x 815-890
        m = (x[k0:k1 + 1] >= 815) & (x[k0:k1 + 1] <= 890)
        if m.any():
            mar = q[m][:, ~HAS_A].max(1) - q[m].max(1)
            u = h[m]
            print("      approach 815-890: release margin " + " ".join(f"{v:.1f}" for v in mar)
                  + " | u432 " + " ".join(f"{v:.0f}" for v in u[:, 432]) + " | u349 " + " ".join(f"{v:.0f}" for v in u[:, 349])
                  + " | u177 " + " ".join(f"{v:.0f}" for v in u[:, 177]))
