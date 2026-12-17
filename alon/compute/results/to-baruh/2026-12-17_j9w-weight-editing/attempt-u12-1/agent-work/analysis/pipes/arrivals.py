"""Per episode and tall pipe (p3 block x 722, p4 block x 898): how Mario first arrived at the pipe and why the
first attempt failed or succeeded.
Usage: python arrivals.py CALL

Arrival row r = first row of the episode with x_before >= BX - 4 (BX = blocking x).
- If Mario is airborne at r (not on_ground, and the last take-off j < r is after the last ground contact):
  kind 'air' -> jump j. Report x0, dx at take-off, hold length (A held from j on), the release decision
  (first non-A decision after j), its a_pref and random flag, apex row, and outcome (x > BX + 6 later in the same
  flight = cleared; else blocked; died if the episode ended in that flight).
- If Mario arrives on the ground: kind 'ground'. Report the last landing row before r, its x, and whether A was held
  continuously from landing to r (then no jump was possible: 'A held since landing'), or the network had a
  jump chance (can_jump True at some row between landing and r) but did not press A.
Then the time from the arrival until the pipe is passed (x > BX + 10) or the episode ends, and how it ends."""
import sys
import numpy as np
from common import load, SHORT, HOLDS_A, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
ep, st, act, rnd, xb = tr["episode"], tr["step"], tr["action"], tr["random"], tr["x_before"].astype(int)
holdsA = HOLDS_A[act]
og = z["on_ground"].astype(bool)
ends = {r["episode"]: r for r in res["episodes"]}
rows_out = []
for name, BX, lo_zone in [("p3", 722, 640), ("p4", 898, 768)]:
    print(f"\n===== {name}: blocking x {BX} =====")
    for e in range(len(res["episodes"])):
        m = np.flatnonzero(ep == e)
        xe = xb[m]
        k = np.flatnonzero(xe >= BX - 4)
        if not k.size:
            continue
        r = m[k[0]]
        # passed?
        kp = np.flatnonzero(xe >= BX + 10)
        passed_step = st[m[kp[0]]] if kp.size else None
        # last ground row before r (exclusive) and last take-off
        before = m[m < r]
        gr = before[og[before]]
        last_ground = gr[-1] if gr.size else -1
        js = before[z["jump_start"][before]]
        last_js = js[-1] if js.size else -1
        airborne = (not og[r]) and last_js >= 0 and last_js >= last_ground
        info = ""
        if airborne:
            j = last_js
            h = 0
            while j + h < m[-1] + 1 and ep[j + h] == e and holdsA[j + h] and not (h > 0 and og[j + h]):
                h += 1
            rel = j + h
            relinfo = (f"release s{st[rel]} {SHORT[act[rel]]}{'*' if rnd[rel] else ''} a_pref {z['a_pref'][rel]:+.2f}"
                       if rel <= m[-1] and not og[rel] else "held to landing")
            # outcome of this flight
            f = j + 1
            while f <= m[-1] and not og[f]:
                f += 1
            fl = np.arange(j, min(f, m[-1]) + 1)
            cleared = (xb[fl] > BX + 6).any()
            apex = z["mario_row_bottom"][fl][z["mario_row_bottom"][fl] >= 0].min()
            kind = "air"
            info = (f"take-off s{st[j]} x0 {xb[j]} dx {z['dx'][j]:.0f} (prev {z['dx_prev'][j]:.0f}) row0 {z['mario_row_bottom'][j]} "
                    f"hold {h} {relinfo} apex {apex} -> {'CLEARED' if cleared else 'not cleared'}")
        else:
            kind = "ground"
            # landing before r: the first on_ground row after the last airborne stretch
            land = last_ground
            t = last_ground
            while t - 1 >= m[0] and og[t - 1]:
                t -= 1
            land = t
            seg = np.arange(land, r + 1)
            heldA = holdsA[seg].all()
            cj = z["can_jump"][seg]
            info = (f"landed s{st[land]} x {xb[land]} a_run {z['a_run'][land]} ; ground rows to arrival {len(seg)-1}; "
                    f"A held all the way: {heldA}; can_jump rows: {int(cj.sum())}; actions: "
                    + " ".join(f"{SHORT[act[q]]}{'*' if rnd[q] else ''}" for q in seg[-8:]))
        endinfo = ends[e]
        print(f"ep {e:2d} arrive s{st[r]} x {xb[r]} {kind:6s} | {info} | passed at s{passed_step} | "
              f"ep end {endinfo['end']} max_x {endinfo['max_x']}")
        rows_out.append((name, e, kind, st[r], passed_step))
