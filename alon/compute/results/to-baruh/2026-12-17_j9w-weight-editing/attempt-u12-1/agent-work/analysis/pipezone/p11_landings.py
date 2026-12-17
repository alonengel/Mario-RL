"""Every landing on the ground (feet row >= 66) in the gap between pipes 2 and 3 (x 640..721) and between pipes 3 and 4
(x 770..897), both calls. For each landing:
  - how Mario came: previous support (pipe-2 top / pipe-3 top / ground / base hop) and how he left it
    (walk-off = left the support without a jump_start; hop/jump = jump_start on it), A pressed during the descent,
  - A state at the landing: held in the decision before the landing row (a_held_prev) and in the landing row,
  - nearest ground enemy (objects with bottom >= 66) relative x at the landing and its motion over the next 2 rows,
  - outcome within the next 25 decisions: DIED (episode ended dead), BASE (reached the pipe base on the ground),
    CLEAR (crossed the next pipe), JUMPED (a new jump_start before any of these), else '-'.
Usage: python p11_landings.py CALL [GAP]   (GAP = 23 or 34; default both)"""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A, HERE

call = int(sys.argv[1])
gaps = [int(sys.argv[2])] if len(sys.argv) > 2 else [23, 34]
res, tr, z = load(call)
o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
byrow = {}
for j, r in enumerate(o["row"]):
    byrow.setdefault(int(r), []).append(j)
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"].astype(int), tr["action"], tr["random"]
n = len(ep)
rowB = z["mario_row_bottom"].astype(int)
og = z["on_ground"].astype(bool)
ends = {r["episode"]: r for r in res["episodes"]}
GAP = {23: (640, 721, 722, 740), 34: (770, 897, 898, 916)}   # x range of the gap, base x, crossing x


def enemies(i):
    out = []
    for j in byrow.get(i, []):
        if o["bottom"][j] >= 66 and o["npx"][j] >= 4 and -60 <= o["lx"][j] - xb[i] <= 120:
            out.append(o["lx"][j] - xb[i])
    return sorted(out, key=abs)


for g in gaps:
    lo, hi, bx, cx = GAP[g]
    print(f"\n===== call {call}: landings in gap {g} (x {lo}..{hi}) =====")
    print(" ep step    x | came from (leave step, how) | A in descent | Aprev Aland | enemy rel x (next) | outcome")
    stats = {}
    for i in range(1, n):
        if ep[i] != ep[i - 1] or st[i] != st[i - 1] + 1:
            continue
        if not (og[i] and not og[i - 1] and rowB[i] >= 66 and lo <= xb[i] <= hi):
            continue
        e = ep[i]
        # walk back to the last on-ground row (support) before this flight
        k = i - 1
        while k > 0 and ep[k] == e and not og[k]:
            k -= 1
        if ep[k] != e:
            continue
        sup_row, sup_x = rowB[k], xb[k]
        if sup_row <= 58 and 600 <= sup_x <= 650:
            sup = "p2top"
        elif sup_row <= 52 and 730 <= sup_x <= 780:
            sup = "p3top"
        elif sup_row >= 66:
            sup = f"gnd{sup_x}"
        else:
            sup = f"r{sup_row}x{sup_x}"
        # how left: jump_start at or after k (within the flight)?
        js = [t for t in range(k, i) if z["jump_start"][t]]
        how = f"jump@{st[js[0]]}" if js else "walk-off"
        # A pressed during descent (descending rows of the flight)
        desc = [t for t in range(k + 1, i) if z["descending"][t]]
        a_desc = "".join("A" if HOLDS_A[act[t]] else "." for t in desc[-4:])
        a_prev = HOLDS_A[act[i - 1]]
        a_land = HOLDS_A[act[i]]
        en = enemies(i)
        en2 = enemies(i + 2) if i + 2 < n and ep[i + 2] == e else []
        # outcome
        out = "-"
        for t in range(i + 1, min(i + 26, n)):
            if ep[t] != e:
                out = "DIED" if ends[e]["end"] == "died" else "END"
                break
            if xb[t] > cx:
                out = "CLEAR"
                break
            if og[t] and xb[t] >= bx - 1 and rowB[t] >= 66:
                out = "BASE"
                break
            if z["jump_start"][t]:
                out = f"JUMP@{st[t]}"
                break
        else:
            if i + 26 >= n or ep[min(i + 26, n - 1)] != e:
                out = "DIED" if ends[e]["end"] == "died" else "END"
        if out == "-" and ep[min(i + 25, n - 1)] != e:
            out = "DIED"
        key = ("Aheld" if a_prev else "Arel") + "/" + out.split("@")[0]
        stats[key] = stats.get(key, 0) + 1
        print(f" {e:2d} {st[i]:4d} {xb[i]:4d} | {sup:8s} {st[k]:4d} {how:9s} | {a_desc:4s} | {'A' if a_prev else '.'}{'*' if rnd[i-1] else ' '}   {'A' if a_land else '.'}{'*' if rnd[i] else ' '}  | "
              f"{' '.join(f'{v:+.0f}' for v in en[:2]):10s} ({' '.join(f'{v:+.0f}' for v in en2[:2])}) | {out}")
    print("summary (A held in the decision before landing / outcome):", dict(sorted(stats.items())))
