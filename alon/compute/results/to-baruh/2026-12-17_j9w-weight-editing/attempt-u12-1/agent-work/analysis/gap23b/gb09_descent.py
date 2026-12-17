"""Lever (b) upper bound: what would a PERFECT 'release only while high' rule (feet row <= 60 in the gap descent) buy?
For every gap touchdown (gb07 TD) in calls 1-5, the step-4 greedy decisions on the recorded descent observations
(GD rows; after the apex A does not change the trajectory, so these observations stay valid when only A changes):
  pressA_hi  : step 4 holds/presses A at some GD row with feet <= 60
  pressA_lo  : step 4 holds/presses A at some GD row with feet >= 61 (incl. PRE, the last airborne decision)
  class      : CLEAN  = no A in the descent (step 4 touches down with A released)
               HI_ONLY = A only while high -> a perfect high-only release would give an A-released touchdown
               LO      = A at a low row (PRE etc.) -> the high-only release does not help
Also uses the recorded actions (random ones included) for the recorded A state at the touchdown.
Prints per call the counts and every non-CLEAN touchdown with its rows; writes out_gb09_descent.txt.
Usage: python work/analysis/gap23b/gb09_descent.py"""
import numpy as np
from gblib import load, HERE, cache, HA, SHORT, apref

S = dict(np.load(HERE / "sets_gb.npz"))
lines = []
tot = {}
for call in (1, 2, 3, 4, 5):
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    pos = {int(r): k for k, r in enumerate(rows)}
    q4 = c["q"]
    g4 = q4.argmax(1)
    ap4 = apref(q4)
    ft = z["mario_row_bottom"]
    xb, ep, st, act, rnd = tr["x_before"], tr["episode"], tr["step"], tr["action"], tr["random"]
    td_rows = rows[S[f"c{call}_TD"]]
    gd = S[f"c{call}_GD"]
    cnt = {"CLEAN": 0, "HI_ONLY": 0, "LO": 0}
    for i in td_rows:
        e = ep[i]
        # descent rows of this touchdown: GD rows j < i in the same flight (consecutive steps)
        js = []
        j = i - 1
        while j >= 0 and ep[j] == e and st[j] == st[i] - (i - j) and not z["on_ground"][j]:
            k = pos.get(j, -1)
            if k >= 0 and gd[k]:
                js.append(j)
            j -= 1
        js = js[::-1]
        if not js:
            continue
        hi = [j for j in js if 0 <= ft[j] <= 60]
        lo = [j for j in js if ft[j] >= 61]
        pa_hi = any(HA[g4[pos[j]]] for j in hi)
        pa_lo = any(HA[g4[pos[j]]] for j in lo)
        cls = "LO" if pa_lo else ("HI_ONLY" if pa_hi else "CLEAN")
        cnt[cls] += 1
        rec_A = HA[act[i - 1]] if i - 1 >= 0 and ep[i - 1] == e else False
        died = res["episodes"][e]["end"] == "died" and res["episodes"][e]["max_x"] < 740
        if cls != "CLEAN" or died:
            desc = " ".join(f"{xb[j]}/ft{ft[j]}:{SHORT[g4[pos[j]]]}({ap4[pos[j]]:+.2f}){'[' + SHORT[act[j]] + '*]' if rnd[j] else ''}" for j in js)
            lines.append(f"c{call} e{e:2d} TD s{st[i]} x{xb[i]} ft{ft[i]} {cls:7s} recA{'!' if rec_A else '-'} "
                         f"{'DIED<740' if died else 'X3'} | {desc}")
    tot[call] = cnt
    lines.append(f"== call {call}: " + ", ".join(f"{k} {v}" for k, v in cnt.items()))
txt = "\n".join(lines)
print(txt)
(HERE / "out_gb09_descent.txt").write_text(txt + "\n", encoding="utf-8")
