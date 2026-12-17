"""Table of every unique recorded encounter with the goomba pair between pipe 3 and pipe 4 (x 735..900).
For each decision: x, action, located gap to the nearest goomba (px; negative = overlapping), Mario's feet height (px),
greedy-Q gaps under the CURRENT network (step 2): best A-action minus best non-A action, Q[L+A] - best, and units."""
import numpy as np

from common import CUR, SHORT, HAS_A, load_net, qh, rows_of, trace
from locate import locate_episode, summary

ENC = {0: [2, 5, 9, 10, 12, 17, 18, 20, 21, 24, 26], 1: [2, 3, 4, 5, 6, 10, 15, 18, 20, 22, 26, 28],
       2: [7, 8, 11, 20, 26, 28]}
w = load_net(CUR)
for call, eps in ENC.items():
    t = trace(call)
    for e in eps:
        rows = rows_of(t, e)
        x = t["x_before"][rows]
        # first decision after leaving pipe 3 for good: last index with x <= 735 before x first exceeds 770
        k770 = np.flatnonzero(x > 770)
        if len(k770) == 0:
            continue
        k0 = np.flatnonzero(x[:k770[0]] <= 735)
        k0 = k0[-1] if len(k0) else 0
        k1 = np.flatnonzero(x > 905)
        k1 = k1[0] if len(k1) else len(rows) - 1
        k1 = min(k1, k0 + 45)
        loc = locate_episode(t, rows[:k1 + 1])
        res = t["res"]["episodes"][e]
        print(f"\n=== call {call} ep {e}: max_x {res['max_x']} {res['end']} (len {res['length']})")
        sel = rows[k0:k1 + 1]
        q, h, z = qh(w, t["feat"][sel])
        for j, i in enumerate(sel):
            L = loc[k0 + j]
            gap, feet = summary(L)
            qq = q[j]
            bestA = qq[HAS_A].max()
            bestN = qq[~HAS_A].max()
            g = int(qq.argmax())
            a = t["action"][i]
            print(f"  s{t['step'][i]:4d} x{x[k0 + j]:4d} {SHORT[a]:>3s}{'*' if t['random'][i] else ' '}"
                  f"{'' if g == a or t['random'][i] else '(g' + SHORT[g] + ')'} gap {gap:5.0f} feet {feet:4.0f} | "
                  f"A-nonA {bestA - bestN:6.2f} La-best {qq[7] - qq.max():6.2f} Rab-best {qq[4] - qq.max():6.2f} | "
                  f"u122 {h[j, 122]:5.1f} u139 {h[j, 139]:5.1f} u432 {h[j, 432]:5.1f} maxQ {qq.max():5.1f}")
