"""First divergences of every game, call 4 (try3) -> call 5 (try4).
Both calls have the same random start and the same random schedule per decision index, so a game is identical in both
calls up to the first decision whose recorded action differs; that decision has the same observation in both calls.
For each game:
  * first differing recorded action: step, x, zone, state, actions, and the deciding step-4 edit, evaluated on that
    observation (exact pre-activations of the call-5 cache): try3 + U12 alone, try3 + G1R alone, try4 - U12, try4 - G1R;
  * first differing picture (newest frame);
  * every differing action before the first differing picture, with the deciding edit (removing it alone from try4
    changes the try4 greedy on the call-5 observation) - the cause of the physical divergence is among these;
  * max x in both calls.
Usage: python work/analysis/critic3/q07_divergence.py"""
import numpy as np

from q00_lib import load, SH, HA, HL, full_rows, state_str, ZNAMES, edit_term

d = load(5)
res4, tr4, _ = full_rows(4)
res5, tr5, _ = full_rows(5)
q4 = d["Q_try4"].astype(np.float64)
q3 = d["Q_try3"].astype(np.float64)
tU, tG = edit_term(d, "U12"), edit_term(d, "G1R")
g4, g3 = q4.argmax(1), q3.argmax(1)
on = {"U12": (q3 + tU).argmax(1), "G1R": (q3 + tG).argmax(1)}
off = {"U12": (q4 - tU).argmax(1), "G1R": (q4 - tG).argmax(1)}
print(f"check: try3 + both terms == try4 greedy on {np.mean((q3 + tU + tG).argmax(1) == g4) * 100:.3f}% of rows")
sums = {}
for ep in range(30):
    m4 = np.flatnonzero(tr4["episode"] == ep)
    m5 = np.flatnonzero(tr5["episode"] == ep)
    n = min(len(m4), len(m5))
    da = np.flatnonzero(tr4["action"][m4[:n]] != tr5["action"][m5[:n]])
    dp = np.flatnonzero([not np.array_equal(tr4["picture"][m4[k]], tr5["picture"][m5[k]]) for k in range(n)])
    mx4, mx5 = res4["episodes"][ep]["max_x"], res5["episodes"][ep]["max_x"]
    if not len(da) and not len(dp):
        print(f"\ne{ep:2d}: identical over {n} decisions; max x {mx4} -> {mx5}")
        sums.setdefault("identical", []).append(mx5 - mx4)
        continue
    ka = da[0] if len(da) else n
    kp = dp[0] if len(dp) else n
    st = int(tr5["step"][m5[ka]])
    i = d["row_of"].get((ep, st))
    a4, a5 = int(tr4["action"][m4[ka]]), int(tr5["action"][m5[ka]])
    rnd = bool(tr5["random"][m5[ka]]) or bool(tr4["random"][m4[ka]])
    if i is None:
        who = "n/a (no valid observation)"
        line = f"s{st} x{tr5['x_before'][m5[ka]]} {SH[a4]}->{SH[a5]} random={rnd}"
    else:
        who_on = [e for e in on if on[e][i] != g3[i]]
        who_off = [e for e in off if off[e][i] != g4[i]]
        who = "+".join(sorted(set(who_on) | set(who_off))) or "joint"
        aflip = "A->noA" if HA[a4] and not HA[a5] else "noA->A" if HA[a5] and not HA[a4] else ""
        lflip = "L->noL" if HL[a4] and not HL[a5] else "noL->L" if HL[a5] and not HL[a4] else ""
        line = (f"s{st:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} {state_str(d, i):4s} "
                f"ft{d['mario_row_bottom'][i]:3d} Ap{d['a_held_prev'][i]:2d} {SH[a4]:>3s}->{SH[a5]:<3s} {aflip} {lflip} "
                f"pre227 {d['pre4'][i, 12] + 16:5.1f} pre122 {d['pre4'][i, 5] + 18.5:5.1f}")
    sums.setdefault(who, []).append(mx5 - mx4)
    xp = int(tr5["x_before"][m5[kp]]) if kp < n else -1
    print(f"\ne{ep:2d}: first differing action {line} decided by {who}; first differing picture "
          f"s{int(tr5['step'][m5[kp]]) if kp < n else -1} (x {xp}); max x {mx4} -> {mx5} ({mx5 - mx4:+d}); "
          f"call-5 end {res5['episodes'][ep]['end']} at length {res5['episodes'][ep]['length']}")
    for k in da[da <= kp]:
        s = int(tr5["step"][m5[k]])
        j = d["row_of"].get((ep, s))
        if j is None:
            print(f"      s{s:3d} (no valid observation)")
            continue
        w = ",".join(e for e in off if off[e][j] != g4[j]) or "-"
        print(f"      s{s:3d} x{tr5['x_before'][m5[k]]:5d} {state_str(d, j):4s} ft{d['mario_row_bottom'][j]:3d} "
              f"{SH[tr4['action'][m4[k]]]:>3s}{'*' if tr4['random'][m4[k]] else ' '} -> "
              f"{SH[tr5['action'][m5[k]]]:<3s}{'*' if tr5['random'][m5[k]] else ' '} decided by {w}")
print("\nsum of max-x changes by the deciding edit of the first differing action:")
tot = 0
for k, v in sums.items():
    tot += sum(v)
    print(f"  {k:28s}: {len(v):2d} games, sum {sum(v):+6d}, mean {np.mean(v):+7.1f}, list {v}")
print(f"  total {tot:+d} = 30 x {tot / 30:+.2f}")
