"""Compact table of the unique pipe-3 -> goomba pair -> pipe-4 encounters: in-air L+A count after leaving pipe 3
(x 740-805), whether A was pressed (A action after a no-A action) while Mario was still >= 6 px up in the last
decisions before landing, located gap to the left goomba at the last airborne decision (feet 9-30 px), outcome."""
import numpy as np

from common import HAS_A, SHORT, rows_of, trace
from locate import COLPX, ROWPX

ENC = {0: [2, 5, 9, 10, 12, 17, 18, 20, 21, 24, 26], 1: [2, 3, 4, 5, 6, 10, 15, 18, 20, 22, 26, 28],
       2: [7, 8, 11, 20, 26, 28]}
for call, eps in ENC.items():
    t = trace(call)
    L = np.load(f"<packet>/work/agents2/late-enemies/loc_{call}.npz")
    for e in eps:
        rows = rows_of(t, e)
        x = t["x_before"][rows]
        k = np.flatnonzero((x >= 740) & (x <= 840))
        if len(k) == 0:
            continue
        acts = t["action"][rows]
        seg = k[(x[k] <= 805)]
        nla = int(sum(acts[j] == 7 for j in seg))
        feet = np.where(L["mr"][rows, 1] >= 0, (72 - L["mr"][rows, 1] - 1) * ROWPX, np.nan)
        # last airborne decision with feet 9..30 between x 780 and 840
        cand = [j for j in k if 780 <= x[j] <= 840 and 9 <= feet[j] <= 30]
        gtxt = "-"
        if cand:
            j = cand[0]
            i = rows[j]
            gaps = [(L["g"][i, q, 0] - L["mc"][i, 1]) * COLPX for q in range(min(L["ng"][i], 4)) if L["g"][i, q, 1] >= L["mc"][i, 0]]
            gtxt = f"x{x[j]} feet {feet[j]:.0f} gap {min(gaps):.0f}" if gaps else f"x{x[j]} feet {feet[j]:.0f} gap none"
        # A pressed late in the air: A-action after a non-A action at feet 6..25, x 780-830
        late = [f"x{x[j]}({feet[j]:.0f}px)" for j in k if 780 <= x[j] <= 830 and HAS_A[acts[j]] and j > 0
                and not HAS_A[acts[j - 1]] and 6 <= feet[j] <= 25]
        res = t["res"]["episodes"][e]
        died_here = res["max_x"] < 880
        seq = " ".join(f"{x[j]}{SHORT[acts[j]]}{'*' if t['random'][rows[j]] else ''}" for j in k[:14])
        print(f"c{call} e{e:2d} {'DIED ' + str(res['max_x']) if died_here else 'passed':10s} L+A in air {nla} | first low-air: {gtxt:28s}"
              f" | late A press: {','.join(late) or '-':16s} | {seq}")
