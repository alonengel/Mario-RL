"""Critical-decision groups of the pit approach (calls 000 / 001), defined from the locator phases and actions.
groups() -> dict name -> list of (call, trace row). Used by p5_contrib.py / p6_units.py."""
import numpy as np

from pitcommon import HAS_A, load_call

LEFT = {6, 7, 8, 9}
# normal full jumps; call 0 ep 9 is the identical game to call 1 ep 9 (same decisions), so it is left out of the groups
C1_CROSS = {(1, 3), (1, 4), (1, 9), (1, 10), (1, 11), (1, 12), (1, 24), (1, 26), (0, 12)}
RESCUED = {(1, 8), (0, 2), (0, 17)}
DEATHS = {(1, 5), (1, 6), (1, 7), (1, 16), (1, 18), (0, 26)}
_cache = {}


def D(call):
    if call not in _cache:
        _cache[call] = load_call(call)
    return _cache[call]


def ep_rows(call, e):
    d = D(call)
    return [i for i in np.flatnonzero(d["ep"] == e) if not np.isnan(d["y"][i])]


def at(call, e, x):
    d = D(call)
    r = [i for i in ep_rows(call, e) if d["x"][i] == x]
    assert len(r) == 1, (call, e, x, r)
    return (call, r[0])


def groups():
    g = {}
    # ground braking: G rows x 1075-1106, policy L-family
    g["BRAKE_G"] = []
    g["TRAP_G"] = []
    g["APEX_AIR"] = []
    g["TAKEOFF"] = []
    g["HOLD2"] = []
    g["GROUND_RB_1030_1110"] = []
    for (call, e) in sorted(C1_CROSS | RESCUED | DEATHS):
        d = D(call)
        rows = ep_rows(call, e)
        for k, i in enumerate(rows):
            x, a, ph = d["x"][i], d["act"][i], d["phase"][i]
            if d["rnd"][i]:
                continue
            if ph == "G" and 1075 <= x <= 1106 and a in LEFT:
                g["BRAKE_G"].append((call, i))
            if ph == "G" and 1030 <= x <= 1110 and d["prevA"][i] and a in (2, 4):
                g["TRAP_G"].append((call, i))
            if ph == "G" and 1030 <= x <= 1110 and a in (1, 3, 0):
                g["GROUND_RB_1030_1110"].append((call, i))
            if (call, e) in C1_CROSS and ph in "UDA" and 1075 <= x <= 1106:
                g["APEX_AIR"].append((call, i))
            if (call, e) in C1_CROSS and ph == "G" and 995 <= x <= 1030 and HAS_A[a] and not d["prevA"][i]:
                g["TAKEOFF"].append((call, i))
                # the next row (ascent decision 2)
                if k + 1 < len(rows) and not d["rnd"][rows[k + 1]]:
                    g["HOLD2"].append((call, rows[k + 1]))
    g["EDGE_PRESS"] = [at(1, 8, 1098), at(0, 2, 1096), at(0, 17, 1091)]
    g["EARLY_PRESS"] = [at(1, 6, 992), at(1, 7, 973), at(1, 8, 988), at(0, 2, 975), at(0, 26, 973), at(1, 11, 987)]
    g["CUT"] = [at(1, 6, 1002), at(1, 7, 987), at(1, 8, 999), at(1, 16, 999), at(0, 2, 988), at(0, 26, 986)]
    g["AIRPRESS"] = [at(1, 6, 1025), at(1, 7, 1008), at(1, 8, 1035), at(1, 16, 1034), at(1, 18, 1017), at(0, 26, 1007)]
    g["RELEASE_AT_LANDING"] = [at(1, 3, 987), at(1, 4, 993), at(1, 12, 993), at(1, 26, 1002), at(1, 9, 990), at(0, 12, 962)]
    return g


if __name__ == "__main__":
    from pitcommon import NAMES, SHORT
    for k, v in groups().items():
        print(f"{k:20s} n={len(v):3d}: " + ", ".join(f"c{c}e{D(c)['ep'][r]}x{D(c)['x'][r]}{SHORT[NAMES[D(c)['act'][r]]]}" for c, r in v))
