"""Gap 3-4 traversals (pipe-3 top -> pipe 4) in every call, one line per game.
For each game that reaches x >= 736: the decisions from the last row on the pipe-3 top (x 722-770, feet 48-51, on the
ground) until x >= 944 or the end of the game, compacted as x:action:feet:state, plus
  - landing: first on_ground row at x >= 770 after leaving the pipe-3 top; A held in the previous decision there;
  - 'Apress-desc': decisions in the descent (airborne, x >= 770, before the landing) whose recorded action holds A;
  - E122 / E4: rows of the descent and landing decided by the step-3 edits (call 4 = on-policy; other calls = replay
    of try3 on their observations, reported as 'would');
  - base wait: rows at x 893-898 on the ground before passing pipe 4;
  - outcome: passed pipe 4 (max x >= 944) or died (max x).
Usage: python work/analysis/critic2/k05_gap34.py CALL [--full]"""
import sys

import numpy as np

from k00_lib import load, nets, SH, HA, HL, state_str

call = int(sys.argv[1])
full = "--full" in sys.argv
W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
d = load(call)
h = np.maximum(d["pre3"].astype(np.float64), 0)
q3 = d["Q_try3"].astype(np.float64)
g3 = q3.argmax(1)
t122 = np.zeros_like(q3)
t122[:, 5] = 0.6 * h[:, 122]
t4 = h[:, [4]] * W3[:, 4][None, :]
dec122 = (q3 - t122).argmax(1) != g3
dec4 = (q3 - t4).argmax(1) != g3
ST = {"gnd": "G", "asc": "^", "desc": "v", "apex": "-", "?": "?"}
summary = []
for ep in range(30):
    m = np.flatnonzero(d["episode"] == ep)
    if not len(m) or d["ep_max"][m[0]] < 736:
        continue
    x = d["x_before"][m]
    ft = d["mario_row_bottom"][m]
    og = d["on_ground"][m]
    # last row on the pipe-3 top before the first row with x >= 770
    first770 = np.flatnonzero(x >= 770)
    if not len(first770):
        continue
    k770 = first770[0]
    top = [k for k in range(k770) if 722 <= x[k] <= 770 and 47 <= ft[k] <= 51 and og[k]]
    k0 = top[-1] if top else max(k770 - 2, 0)
    pass_k = np.flatnonzero(x >= 944)
    k1 = pass_k[0] if len(pass_k) else len(m) - 1
    seg = list(range(k0, k1 + 1))
    land = None
    for k in range(k770, k1 + 1):
        if og[k] and ft[k] >= 69:
            land = k
            break
    parts, apress, e122, e4, wait = [], 0, [], [], 0
    for k in seg:
        i = m[k]
        s = state_str(d, i)
        tag = ""
        if dec122[i]:
            tag += "!"
            e122.append(k)
        if dec4[i]:
            tag += "#"
            e4.append(k)
        parts.append(f"{x[k]}:{SH[d['action'][i]]}{'*' if d['random'][i] else ''}{tag}:{ft[k]}{ST[s]}")
        if land is not None and k770 <= k < land and not og[k] and HA[d["action"][i]]:
            apress += 1
        if 893 <= x[k] <= 898 and og[k]:
            wait += 1
    mx = d["ep_max"][m[0]]
    out = "PASS" if mx >= 944 else f"DIED {mx}"
    lx = x[land] if land is not None else -1
    lA = d["a_held_prev"][m[land]] if land is not None else -9
    summary.append((ep, lx, lA, apress, len(e122), len(e4), wait, out))
    print(f"e{ep:2d} land x {lx:4d} Aheld {lA:2d} | A in descent {apress} | E122 {len(e122)} E4 {len(e4)} | base wait "
          f"{wait:3d} | {out}")
    if full:
        print("     " + " ".join(parts))
n = len(summary)
print(f"\ncall {call}: {n} traversals; passed pipe 4: {sum(s[7] == 'PASS' for s in summary)}; "
      f"A held at landing: {sum(s[2] == 1 for s in summary)}; base waits (>= 3 rows): {sum(s[6] >= 3 for s in summary)}")
for lab, sel in (("A held at landing", [s for s in summary if s[2] == 1]),
                 ("A released at landing", [s for s in summary if s[2] == 0])):
    print(f"   {lab}: {len(sel)} games, passed {sum(s[7] == 'PASS' for s in sel)}, base waits "
          f"{sum(s[6] >= 3 for s in sel)}")
