"""Event list of every far game (max x > 1540) of calls 0-5, from x >= 1540 to the end (recorded play):
  JUMP  : recorded jump start (state table jump_start) with x, dK / dG1, hold (consecutive A decisions from the start),
          try4 a_pref at the start, and whether A was released at k1 ('k1rel')
  LAND  : touchdown (state table 'landing', or on_ground after an airborne row) with A held or released, dK / dG1
  BLOCK : airborne or ground row where Mario held Right in the previous decision and did not advance (dx_prev <= 0)
  RAND  : random action
  END   : last row, max x, end
Usage: python work/analysis/koopa/ko17_events.py > work/analysis/koopa/out_ko17_events.txt
"""
import numpy as np
from kolib import load, cache, short, HERE, a_pref

T = dict(np.load(HERE / "tracks.npz"))
tkey = {(int(c), int(r)): k for k, (c, r) in enumerate(zip(T["call"], T["row"]))}
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
for call in (0, 2, 4, 5):
    res, tr, z = load(call)
    c = cache(call)
    pos = {r: k for k, r in enumerate(c["rows"])}
    for r in res["episodes"]:
        if r["max_x"] <= 1540:
            continue
        e = r["episode"]
        idx = np.flatnonzero(tr["episode"] == e)
        m = idx[tr["x_before"][idx] >= 1540]
        m = np.arange(m[0], idx[-1] + 1)
        print(f"=== c{call} e{e}: max x {r['max_x']} ({r['end']})")

        def dist(i):
            k = tkey.get((call, int(i)))
            if k is None:
                return ""
            s = ""
            if np.isfinite(T["dK"][k]):
                s += f" dK {T['dK'][k]:+.0f}"
            if np.isfinite(T["dG1"][k]):
                s += f" dG1 {T['dG1'][k]:+.0f}"
            return s
        for i in m:
            st, x = int(tr["step"][i]), int(tr["x_before"][i])
            ap = f" aP4 {a_pref(c['q4'][pos[i]]):+.2f}" if i in pos else ""
            a = int(tr["action"][i])
            if tr["random"][i]:
                print(f"   s{st} x{x} RAND {short(a)}*{ap}")
            if z["jump_start"][i]:
                hold = 0
                j = i
                while j <= idx[-1] and HA[int(tr["action"][j])]:
                    hold += 1
                    j += 1
                k1rel = " k1rel" if hold == 1 else ""
                print(f"   s{st} x{x} JUMP {short(a)}{'*' if tr['random'][i] else ''} hold {hold}{k1rel} ft {z['mario_row_bottom'][i]}"
                      f"{dist(i)}{ap}")
            prev_air = i - 1 in m and not z["on_ground"][i - 1]
            if z["landing"][i] or (z["on_ground"][i] and prev_air and i > m[0]):
                ah = z["a_held_prev"][i]
                print(f"   s{st} x{x} LAND {'A-HELD' if ah == 1 else 'A-released'} ft {z['mario_row_bottom'][i]}{dist(i)}"
                      f" (action {short(a)}){ap}")
            if i > m[0] and z["prev_action"][i] in (1, 2, 3, 4) and z["dx_prev"][i] <= 0:
                print(f"   s{st} x{x} BLOCK ft {z['mario_row_bottom'][i]} (dx_prev {z['dx_prev'][i]:+.0f})")
        i = idx[-1]
        print(f"   s{int(tr['step'][i])} x{int(tr['x_before'][i])} END ft {z['mario_row_bottom'][i]}{dist(i)}")
