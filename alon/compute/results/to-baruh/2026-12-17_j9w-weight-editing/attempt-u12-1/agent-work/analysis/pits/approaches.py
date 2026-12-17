"""Every pit approach in calls 0 and 1: all take-offs in the run-up window, with geometry and decisions.

For each episode whose x reaches pit_left - 140 and each pit:
  take-off = A pressed with A released in the previous decision, feet at ground level (70-74) and rising next.
  For each take-off with x0 in [last_stand - 140, last_stand]: d = last_stand - x0, run-up dx (x0 - previous x),
  hold (consecutive A decisions), release decision (action, a_pref, random), Left / no-direction / random actions while
  airborne, landing x (first return to ground level after rising above row 66) and whether it was beyond the pit.
  Ground-level decisions with A held from the previous decision inside d in [0, 80] are counted as "A-held ground".
Outcome: crossed (x later > pit_right + 10 at ground level, or max x beyond pit_right + 30) / died in the pit.
Usage: python approaches.py"""
import numpy as np
from pitlib import load, SHORT, HOLDS_A, HOLDS_L, HOLDS_R, PIT1, PIT2

for call in (0, 1):
    res, tr, z = load(call)
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
    rb = z["mario_row_bottom"]
    ap = z["a_pref"]
    for pit, (L, R) in (("pit1", PIT1), ("pit2", PIT2)):
        last = L - 4
        print(f"\n===== call {call} {pit} [{L},{R}) last standing x {last}")
        for r in res["episodes"]:
            e = r["episode"]
            m = np.flatnonzero(ep == e)
            if xb[m].max() < last - 140:
                continue
            outcome = "CROSSED" if r["max_x"] > R + 30 else "DIED IN PIT" if r["max_x"] >= L - 10 else "?"
            print(f"-- ep {e:2d} max {r['max_x']} -> {outcome}")
            agnd = [(xb[i], SHORT[act[i]]) for i in m if 0 <= last - xb[i] <= 80 and 70 <= rb[i] <= 74
                    and z["a_held_prev"][i] == 1]
            if agnd:
                print(f"     A held on the ground at d<=80: {len(agnd)} decisions, x " + ",".join(str(a[0]) for a in agnd))
            for k, i in enumerate(m[1:-2], start=1):
                if not (last - 140 <= xb[i] <= last):
                    continue
                if not (HOLDS_A[act[i]] and not HOLDS_A[act[m[k - 1]]] and 70 <= rb[i] <= 74):
                    continue
                if not (rb[m[k + 1]] >= 0 and rb[m[k + 2]] >= 0 and rb[m[k + 2]] < rb[i] - 3):
                    continue
                hold = 0
                j = k
                while j < len(m) and HOLDS_A[act[m[j]]]:
                    hold += 1
                    j += 1
                rel = m[j] if j < len(m) else None
                high = False
                land = None
                lefts, nodir, rands = [], [], []
                for jj in range(k + 1, min(len(m), k + 20)):
                    ii = m[jj]
                    a_prev = act[m[jj - 1]]
                    if HOLDS_L[a_prev]:
                        lefts.append(SHORT[a_prev])
                    elif not HOLDS_R[a_prev]:
                        nodir.append(SHORT[a_prev])
                    if rnd[m[jj - 1]] and jj - 1 > k:
                        rands.append(SHORT[a_prev])
                    if 0 <= rb[ii] <= 66:
                        high = True
                    if high and rb[ii] >= 70:
                        land = ii
                        break
                    if rb[ii] < 0:
                        break
                relstr = (f"k{hold} {SHORT[act[rel]]}{'*' if rnd[rel] else ''} (a_pref {ap[rel]:+.2f})" if rel is not None else "-")
                landstr = f"lands x {xb[land]}" if land is not None else "no landing (fell)"
                print(f"     take-off s{st[i]} x0 {xb[i]} d {last - xb[i]:3d} run-up dx {xb[i] - xb[m[k-1]]:2d} "
                      f"a_pref {ap[i]:+.2f}{' RANDOM' if rnd[i] else ''} | hold {hold} release {relstr} | air: "
                      f"left {len(lefts)} {lefts} no-dir {len(nodir)} random {rands} | {landstr}")
