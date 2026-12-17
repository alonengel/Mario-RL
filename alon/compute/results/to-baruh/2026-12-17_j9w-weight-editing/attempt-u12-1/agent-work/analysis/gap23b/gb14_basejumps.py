"""Base jumps at pipe 2 (a jump start on the ground at x 586-596, feet >= 66) in calls 1-5: the decisions in the flight
(recorded action, step-4 greedy and a_pref on the same observation), the landing (on the pipe-2 top = feet <= 58, or
back at the base), the A state at that landing, what follows on the top (hop = jump start on the top, or walk-off) and
the outcome of the game at the gap (X3 = past x 740).
Writes out_gb14_basejumps.txt.
Usage: python work/analysis/gap23b/gb14_basejumps.py"""
import numpy as np
from gblib import load, HERE, cache, HA, SHORT, apref, vstate

lines = []
summary = []
for call in (1, 2, 3, 4, 5):
    res, tr, z = load(call)
    c = cache(call)
    pos = {int(r): k for k, r in enumerate(c["rows"])}
    q4 = c["q"]
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
    ft, og, js, ahp = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool), z["a_held_prev"]
    n = len(ep)
    for i in np.flatnonzero(js & (xb >= 586) & (xb <= 596) & (ft >= 66)):
        e = ep[i]
        j = i + 1
        rows = []
        while j < n and ep[j] == e and not og[j]:
            rows.append(j)
            j += 1
        if j >= n or ep[j] != e:
            continue
        land = j
        on_top = 0 <= ft[land] <= 58
        desc = []
        for k in [i] + rows:
            kk = pos.get(k, -1)
            s4 = f"{SHORT[q4[kk].argmax()]}({apref(q4[kk])[0]:+.2f})" if kk >= 0 else "?"
            desc.append(f"{xb[k]}/ft{ft[k]}{vstate(z, k)}:{SHORT[act[k]]}{'*' if rnd[k] else ''}|{s4}")
        hold = 0
        k = i
        while k < land and HA[act[k]]:
            hold += 1
            k += 1
        after = ""
        if on_top:
            # next jump start on the top or walk-off
            m = land
            while m < n and ep[m] == e and og[m] and 0 <= ft[m] <= 58:
                if js[m]:
                    h2 = 0
                    k = m
                    while k < n and ep[k] == e and HA[act[k]]:
                        h2 += 1
                        k += 1
                    after = f"TOPJUMP at x{xb[m]} hold{h2}"
                    break
                m += 1
            if not after:
                after = f"TOPWALK off at x{xb[m - 1]}"
        out = "X3" if (xb[ep == e] >= 740).any() else f"died {res['episodes'][e]['max_x']}"
        lines.append(f"c{call} e{e:2d} s{st[i]} base jump x{xb[i]} hold{hold} -> {'TOP' if on_top else 'BASE'} x{xb[land]} "
                     f"A{'!' if ahp[land] == 1 else '-'} {after} => {out}")
        lines.append("      " + " ".join(desc))
        summary.append((call, e, on_top, ahp[land] == 1, after.split(" ")[0] if after else "", out))
txt = "\n".join(lines)
print(txt)
(HERE / "out_gb14_basejumps.txt").write_text(txt + "\n", encoding="utf-8")
