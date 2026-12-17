"""Where the step-4 edits are active and where they decide, calls 0-5 (call 5 = on-policy, calls 0-4 = counterfactual).
U12 = unit 12 = relu(pre227 - 16) -> Left -3.0;  G1R = units 5/6 capped ramp on pre122 -> R+B.
"decides" = removing that edit alone from try4 changes the try4 greedy action (non-random rows only).
Also: largest pre227 before pipe 3 (x < 736) overall and on rows whose greedy action without U12 is Left, and
pre122 at every take-off (can_jump & try4-without-G1R presses A).
Usage: python work/analysis/critic3/q02_fire.py [--list CALL EDIT]"""
import sys

import numpy as np

from q00_lib import load, edit_term, ZNAMES, SH, HA, HL, state_str

args = sys.argv[1:]
if args and args[0] == "--list":
    call, edit = int(args[1]), args[2]
    d = load(call)
    q4 = d["Q_try4"].astype(np.float64)
    g4 = q4.argmax(1)
    t = edit_term(d, edit)
    g0 = (q4 - t).argmax(1)
    pre = d["pre4"]
    act = (pre[:, 12] > 0) if edit == "U12" else (pre[:, 5] > 0)
    print(f"call {call}, edit {edit}: rows where it is active (* = decides; r = random row)")
    for i in np.flatnonzero(act):
        dec = g0[i] != g4[i]
        lead = q4[i, g4[i]] - q4[i, g0[i]] if dec else np.nan
        print(f"  e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} "
              f"{state_str(d, i):4s} ft{d['mario_row_bottom'][i]:3d} dy{d['dy'][i]:5.1f} Aprev{d['a_held_prev'][i]:2d} "
              f"pre227 {pre[i, 12] + 16:6.2f} pre122 {pre[i, 5] + 18.5:6.2f} push {t[i].min() if edit == 'U12' else t[i, 3]:6.2f} "
              f"try4 {SH[g4[i]]:>3s} w/o {SH[g0[i]]:>3s} rec {SH[d['action'][i]]:>3s}{'r' if d['random'][i] else ' '} "
              f"{'*' if dec and not d['random'][i] else ' '} ep_max {d['ep_max'][i]}")
    sys.exit()

for call in range(6):
    d = load(call)
    q4 = d["Q_try4"].astype(np.float64)
    g4 = q4.argmax(1)
    pre = d["pre4"]
    nr = ~d["random"]
    x = d["x_before"]
    print(f"\n===== call {call}: {len(g4)} valid rows")
    for edit, act in (("U12", pre[:, 12] > 0), ("G1R", pre[:, 5] > 0)):
        t = edit_term(d, edit)
        g0 = (q4 - t).argmax(1)
        dec = (g0 != g4) & nr
        print(f"  {edit}: active {act.sum()} rows, decides {dec.sum()} (non-random)")
        for z in range(len(ZNAMES)):
            a, dd = (act & (d["zone"] == z)).sum(), (dec & (d["zone"] == z)).sum()
            if a or dd:
                fl = []
                m = dec & (d["zone"] == z)
                fl.append(f"L->noL {(HL[g0[m]] & ~HL[g4[m]]).sum()}")
                fl.append(f"noL->L {(~HL[g0[m]] & HL[g4[m]]).sum()}")
                fl.append(f"A->noA {(HA[g0[m]] & ~HA[g4[m]]).sum()}")
                fl.append(f"noA->A {(~HA[g0[m]] & HA[g4[m]]).sum()}")
                print(f"     {ZNAMES[z]:8s} active {a:4d} decides {dd:3d}  ({', '.join(fl)})")
    # pre227 before pipe 3
    m = x < 736
    t12 = edit_term(d, "U12")
    g_no12 = (q4 - t12).argmax(1)
    gl = m & HL[g_no12]
    print(f"  pre227 at x<736: max {pre[m, 12].max() + 16:.2f} (all rows), max on greedy-Left (w/o U12) rows "
          f"{pre[gl, 12].max() + 16 if gl.any() else float('nan'):.2f} (n {gl.sum()}); rows with h12>0 at x<736: "
          f"{(m & (pre[:, 12] > 0)).sum()}")
    m2 = x >= 990
    gl2 = m2 & HL[g_no12]
    print(f"  pre227 at x>=990: max {pre[m2, 12].max() + 16 if m2.any() else float('nan'):.2f}; on greedy-Left rows "
          f"{pre[gl2, 12].max() + 16 if gl2.any() else float('nan'):.2f} (n {gl2.sum()}); h12>0 rows at x>=990: "
          f"{(m2 & (pre[:, 12] > 0)).sum()}")
    # pre122 at take-offs
    tg = edit_term(d, "G1R")
    g_nog = (q4 - tg).argmax(1)
    to = (d["can_jump"] == 1) & HA[g_nog]
    print(f"  take-offs (can_jump & greedy w/o G1R holds A): {to.sum()}, max pre122 {pre[to, 5].max() + 18.5:.2f}; "
          f"above 18.5: {(to & (pre[:, 5] > 0)).sum()}")
    hi = pre[:, 5] > 0
    print(f"  pre122 > 18.5 rows by zone: " + ", ".join(f"{ZNAMES[z]} {(hi & (d['zone'] == z)).sum()}"
                                                         for z in range(len(ZNAMES)) if (hi & (d['zone'] == z)).any()))
