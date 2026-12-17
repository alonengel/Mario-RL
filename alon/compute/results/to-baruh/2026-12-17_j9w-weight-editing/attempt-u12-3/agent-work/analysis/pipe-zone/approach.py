"""Approach to pipe 3 (block x 722) and pipe 4 (block x 898): landing after the previous obstacle, A state at landing,
first ground jump press, speed, hold, apex and outcome. Uses Mario's estimated top row (mario_pos.npz).
python work/analysis/pipe-zone/approach.py"""
import numpy as np

from jumps import standing
from pz import HAS_A, HAS_L, HERE, SHORT, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")


def run(xb, x_from, x_after, label):
    print(f"\n=== {label}: approach from x>={x_from} (first decision after the previous pipe) to block x {xb}")
    print("ep  land_pos land_x A@land | first ground press: pos   x  delay  speed(avg3) hold  apex_top apex_x | "
          "policy actions landing->press | result")
    out = []
    for e in range(30):
        rows = np.flatnonzero(t["episode"] == e)
        x = t["x_before"][rows].astype(int)
        act = t["action"][rows]
        rnd = t["random"][rows]
        top = mp["top"][rows]
        n = len(rows)
        st = np.flatnonzero(x >= x_from)
        if not len(st):
            continue
        p0 = int(st[0])
        # landing = first decision >= p0 where Mario stands on flat ground (top >= 65) and x < xb + 3
        land = next((p for p in range(p0, n) if np.isfinite(top[p]) and top[p] >= 65 and x[p] <= xb + 3), None)
        cleared_before_land = next((p for p in range(p0, n) if x[p] > xb + 3), None)
        if land is None or (cleared_before_land is not None and cleared_before_land < land):
            res_ = f"no ground contact before clearing (cleared at pos {cleared_before_land})" if cleared_before_land is not None else f"episode ended ({res['episodes'][e]['end']})"
            print(f"{e:2d}  {'-':>8} {'-':>6}  -    | {res_}")
            continue
        a_land = "held" if (HAS_A[act[land]] and land > 0 and HAS_A[act[land - 1]]) else ("fresh" if HAS_A[act[land]] else "no")
        gp = next((p for p in range(land, n) if p > 0 and HAS_A[act[p]] and not HAS_A[act[p - 1]] and standing(x[p], top[p])
                   and x[p] <= xb + 3), None)
        end_p = next((p for p in range(land, n) if x[p] > xb + 3), n)
        if gp is None or gp > end_p:
            acts = " ".join(SHORT[a] + ("*" if r else "") for a, r in zip(act[land:min(n, land + 10)], rnd[land:min(n, land + 10)]))
            res_ = "cleared" if end_p < n else f"ended {res['episodes'][e]['end']} at x {x[-1]}"
            print(f"{e:2d}  {land:8d} {x[land]:6d}  {a_land:5s}| no ground press before clearing/end   | {acts} | {res_}")
            out.append((e, land, x[land], a_land, -1))
            continue
        h = 0
        while gp + h < n and HAS_A[act[gp + h]]:
            h += 1
        sp = (x[gp] - x[max(0, gp - 3)]) / 3.0
        win = slice(gp, min(n, gp + 14))
        tt = top[win]
        k = int(np.nanargmin(tt)) if np.isfinite(tt).any() else 0
        passed = (x[gp:min(n, gp + 16)] > xb + 3).any()
        acts = " ".join(SHORT[a] + ("*" if r else "") for a, r in zip(act[land:gp + 1], rnd[land:gp + 1]))
        if len(acts) > 70:
            acts = acts[:70] + "..."
        print(f"{e:2d}  {land:8d} {x[land]:6d}  {a_land:5s}| {gp:6d} {x[gp]:4d} {gp - land:5d}  {sp:6.1f}     {h:3d}   "
              f"{tt[k]:5.0f}  {x[gp + k]:5d}   | {acts} | {'CLEARED' if passed else 'blocked/failed'}")
        out.append((e, land, x[land], a_land, gp))
    return out


run(722, 600, 640, "PIPE 3")
run(898, 760, 768, "PIPE 4")
