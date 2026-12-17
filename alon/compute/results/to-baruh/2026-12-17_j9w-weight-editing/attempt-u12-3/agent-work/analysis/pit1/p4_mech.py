"""Part 1: per game (x >= 1000 reached) - jump events in x 940-1140, take-offs, A holds, ground A-held rows, braking,
last ground decision before the pit, outcome. python work/analysis/pit1/p4_mech.py"""
import numpy as np

from pitcommon import HAS_A, NAMES, SHORT, load_call

LEFT = {6, 7, 8, 9}


def describe(call):
    d = load_call(call)
    out = []
    for r in d["res"]["episodes"]:
        if r["max_x"] < 1000:
            continue
        e = r["episode"]
        rows = [i for i in np.flatnonzero(d["ep"] == e) if not np.isnan(d["y"][i]) and 940 <= d["x"][i] <= 1140]
        ph = {i: d["phase"][i] for i in rows}
        ev = []
        takeoffs = []
        for k, i in enumerate(rows):
            a = d["act"][i]
            press = HAS_A[a] and not d["prevA"][i]
            if press:
                nxt = [d["y"][j] for j in rows[k + 1:k + 3]]
                if ph[i] == "G" and any(v < 70 for v in nxt):
                    # hold length: consecutive A decisions from the press
                    hold = 0
                    for j in rows[k:]:
                        if HAS_A[d["act"][j]]:
                            hold += 1
                        else:
                            break
                    endj = rows[k + hold] if k + hold < len(rows) else None
                    end = (f"released by {SHORT[NAMES[d['act'][endj]]]}{'*' if d['rnd'][endj] else ''} at x {d['x'][endj]}"
                           if endj is not None else "held to end")
                    apex = min(d["y"][j] for j in rows[k:k + 14])
                    takeoffs.append((d["x"][i], hold, apex))
                    ev.append(f"TAKEOFF x{d['x'][i]} ({SHORT[NAMES[a]]}{'*' if d['rnd'][i] else ''}, speed {d['dx'][i - 1]}) "
                              f"A held {hold} dec, {end}, apex feet {apex:.0f}")
                elif ph[i] == "G":
                    ev.append(f"press-no-jump x{d['x'][i]} ({SHORT[NAMES[a]]}{'*' if d['rnd'][i] else ''}, feet {d['y'][i]:.0f})")
                else:
                    ev.append(f"AIRPRESS x{d['x'][i]} ({SHORT[NAMES[a]]}{'*' if d['rnd'][i] else ''}, {ph[i]} feet {d['y'][i]:.0f})")
        # landings: airborne -> G
        for k in range(1, len(rows)):
            i, j = rows[k - 1], rows[k]
            if ph[i] in "UDA" and ph[j] == "G":
                ev.append(f"LAND x{d['x'][j]} with A {'HELD' if d['prevA'][j] else 'released'}"
                          f" (decision there: {SHORT[NAMES[d['act'][j]]]}{'*' if d['rnd'][j] else ''})")
        g_held = [i for i in rows if ph[i] == "G" and d["prevA"][i] and HAS_A[d["act"][i]] and 1030 <= d["x"][i] <= 1110]
        brakes = [i for i in rows if ph[i] == "G" and d["act"][i] in LEFT and 1040 <= d["x"][i] <= 1110]
        lastg = [i for i in rows if ph[i] == "G" and d["x"][i] <= 1110]
        lg = lastg[-1] if lastg else None
        ev.sort(key=lambda s: int(s.split(" x")[1].split()[0].strip("()")) if " x" in s else 0)
        out.append((e, r["max_x"], ev, takeoffs, g_held, brakes, lg, d))
    return out


for call in (1, 0):
    print(f"################ call {call}")
    for e, mx, ev, tko, gh, br, lg, d in describe(call):
        status = "CROSS" if mx > 1140 else "DIES "
        print(f"\nep {e:2d} {status} max_x {mx}")
        for s in ev:
            print("   ", s)
        print(f"    ground rows x1030-1110 with A held and A chosen again: "
              + ", ".join(f"{d['x'][i]}:{SHORT[NAMES[d['act'][i]]]}" for i in gh))
        print(f"    braking (L-family on ground x1040-1110): " + ", ".join(f"{d['x'][i]}:{SHORT[NAMES[d['act'][i]]]}"
                                                                         f"{'*' if d['rnd'][i] else ''}(dx {d['dx'][i]})" for i in br))
        if lg is not None:
            print(f"    last ground decision x <= 1110: x {d['x'][lg]} {SHORT[NAMES[d['act'][lg]]]}"
                  f"{'*' if d['rnd'][lg] else ''} prevA {int(d['prevA'][lg])} speed-in {d['dx'][lg - 1]}")
