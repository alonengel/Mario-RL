"""Headline numbers for the report (both calls): stuck rows, time spent at the pipe bases, base-wait lengths until the
first release, base jumps and their outcome, left back-off decisions at the bases.
A 'base visit' = consecutive on-ground rows (feet row >= 66) at the base window (allowing gaps of <= 2 rows).
Usage: python p30_summary.py"""
import numpy as np
from pzc import load, HOLDS_A, HOLDS_L, SHORT

BASES = [("p2", 586, 594, 612), ("p3", 714, 723, 740), ("p4", 890, 899, 916)]
for call in (0, 1):
    res, tr, z = load(call)
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"].astype(int), tr["action"], tr["random"]
    q = tr["q"]
    print(f"\n===== call {call}: rows {len(ep)}, stuck rows (qmax<5) {(q.max(1) < 5).sum()}, games at the time limit "
          f"{sum(r['end'] == 'time_limit' for r in res['episodes'])}")
    for name, lo, hi, cx in BASES:
        rows_at = 0
        waits, outcomes, lefts, jumps = [], [], 0, []
        for e in range(30):
            m = np.flatnonzero(ep == e)
            inb = (xb[m] >= lo) & (xb[m] <= hi) & (z["mario_row_bottom"][m] >= 66) & z["on_ground"][m].astype(bool)
            idx = np.flatnonzero(inb)
            if not idx.size:
                continue
            runs, cur = [], [idx[0]]
            for a, b in zip(idx[:-1], idx[1:]):
                if b - a <= 3:
                    cur.append(b)
                else:
                    runs.append(cur)
                    cur = [b]
            runs.append(cur)
            for run in runs:
                seg = m[run[0]: run[-1] + 1]
                if len(seg) < 2:
                    continue
                rows_at += len(seg)
                lefts += int(HOLDS_L[act[seg]].sum())
                rel = [i for i in seg if not HOLDS_A[act[i]]]
                if rel:
                    i = rel[0]
                    waits.append((int(st[i] - st[seg[0]]), "random" if rnd[i] else "policy"))
                for i in seg:
                    if z["jump_start"][i]:
                        # outcome of the base jump: crossed (x > cx within 14 decisions) or not
                        k = np.arange(i, min(i + 15, m[-1] + 1))
                        k = k[ep[k] == e]
                        ok = (xb[k] > cx).any()
                        h = 0
                        while i + h <= m[-1] and HOLDS_A[act[i + h]]:
                            h += 1
                        cut = act[i + h] if i + h <= m[-1] else -1
                        jumps.append((e, int(st[i]), ok, h, (SHORT[cut] + ("*" if rnd[i + h] else "")) if cut >= 0 else "-"))
        wr = [w for w, s in waits if s == "random"]
        wp = [w for w, s in waits if s == "policy"]
        print(f"  {name} base: {rows_at} rows on the ground at the base, left-action decisions there {lefts}")
        print(f"     waits until the first release: random {len(wr)} (mean {np.mean(wr) if wr else 0:.1f}, median {np.median(wr) if wr else 0:.0f}),"
              f" policy {len(wp)} (mean {np.mean(wp) if wp else 0:.1f})")
        print(f"     base jumps {len(jumps)}, crossed {sum(j[2] for j in jumps)}: " +
              ", ".join(f"ep{e} s{s} {'OK' if ok else 'cut'}(hold {h}, rel {c})" for e, s, ok, h, c in jumps))
