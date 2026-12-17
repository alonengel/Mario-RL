"""Approach to pipe 2 (x 380-600) for every game of calls 1-5: how Mario passed pipe 1 (pipe-1 top contact = on_ground
with feet row 58-63 at x 430-482), the jump that brought him to the pipe-2 run-up (start x, start feet row, A hold),
its descent presses, the run-up landing (x, A held or not), the decisions on the ground until the take-off (actions and
a_pref of the recorded network), the take-off x and the route/outcome from trav_CALL.npy (gb05).
Writes approach_CALL.txt and approach_all.npy (list of dicts over calls 1-5).
Usage: python work/analysis/gap23b/gb06_approach.py"""
import numpy as np
from gblib import load, HERE, SHORT, HA, HL

allrec = []
for call in (1, 2, 3, 4, 5):
    res, tr, z = load(call)
    trav = list(np.load(HERE / f"trav_{call:03d}.npy", allow_pickle=True)) if (HERE / f"trav_{call:03d}.npy").exists() else None
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
    ft, og, js, ahp, ap = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool), z["a_held_prev"], z["a_pref"]
    lines = []
    for e in range(30):
        m = np.flatnonzero(ep == e)
        r = res["episodes"][e]
        tv = trav[e] if trav is not None else {}
        if tv.get("route", "none") in ("none",) or "to_s" not in tv:
            lines.append(f"e{e:2d} max {r['max_x']:4d}  route {tv.get('route', '?')}")
            allrec.append(dict(call=call, ep=e, route=tv.get("route", "?")))
            continue
        k_to = np.flatnonzero((ep == e) & (st == tv["to_s"]))[0]
        # contiguous ground run ending at the take-off
        j = k_to
        while j - 1 >= m[0] and og[j - 1]:
            j -= 1
        k_land = j
        # the jump before the run-up landing: last jump start before k_land
        jprev = m[(m < k_land) & js[m]]
        p1top = m[(m < k_land) & og[m] & (ft[m] >= 58) & (ft[m] <= 63) & (xb[m] >= 430) & (xb[m] <= 482)]
        rec = dict(call=call, ep=e, route=tv["route"], out=tv["out"], to_x=int(xb[k_to]), land_x=int(xb[k_land]),
                   land_A=int(ahp[k_land] == 1), n_ground=int(k_to - k_land), p1top=int(len(p1top) > 0))
        s = f"e{e:2d} max {r['max_x']:4d} {tv['route']:18s} {tv['out']:14s} "
        if len(jprev):
            k = jprev[-1]
            hold = 0
            q = k
            while q < k_land and HA[act[q]]:
                hold += 1
                q += 1
            presses = [f"{'g' if not rnd[q] else 'r'}{SHORT[act[q]]}@{xb[q]}/ft{ft[q]}" for q in range(k + 1, k_land)
                       if HA[act[q]] and not HA[act[q - 1]]]
            rec.update(jump_x=int(xb[k]), jump_ft=int(ft[k]), jump_hold=hold, n_press=len(presses))
            s += f"| prev jump x{xb[k]} ft{ft[k]} hold{hold} presses[{' '.join(presses)}] "
        s += f"| p1top {'Y' if len(p1top) else 'n'} | land x{xb[k_land]} A{'!' if ahp[k_land] == 1 else '-'} | ground: "
        s += " ".join(f"{SHORT[act[q]]}{'*' if rnd[q] else ''}@{xb[q]}({ap[q]:+.2f})" for q in range(k_land, k_to + 1))
        lines.append(s)
        allrec.append(rec)
    (HERE / f"approach_{call:03d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"===== call {call}")
    print("\n".join(lines))
np.save(HERE / "approach_all.npy", np.array(allrec, dtype=object), allow_pickle=True)
