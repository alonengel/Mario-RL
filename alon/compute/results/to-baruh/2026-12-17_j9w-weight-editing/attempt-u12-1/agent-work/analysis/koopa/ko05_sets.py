"""Row sets for the handle scans (calls 0-5, all valid rows, step-4 decisions from the exact cache).
For every valid row: call, row, ep, step, x, feet, ground (state table on_ground or feet 70-74 and not rising), can_jump,
A held before (a_held_prev), recorded jump start, k = decisions since the last recorded jump start of the episode
(while airborne since then; -1 otherwise), try4 greedy, a_pref4, RB_need4 = Q4[greedy] - Q4[R+B], dK / dG1 (tracks.npz).
Sets:
  TK  : Koopa F2 rows = ground, A held before, try4 greedy holds A, Koopa ahead at 0 < dK <= 90 (x 1560-1700)
  TOFF: try4 take-offs = can_jump and try4 greedy holds A (all zones)
  K13 : holds = k in 1..3 after a recorded jump start, rising or apex, try4 greedy holds A (all zones)
Output: work/analysis/koopa/sets.npz
Usage: python work/analysis/koopa/ko05_sets.py
"""
import numpy as np
from kolib import load, cache, HERE, HA

T = dict(np.load(HERE / "tracks.npz"))
tkey = {(int(c), int(r)): k for k, (c, r) in enumerate(zip(T["call"], T["row"]))}
out = {k: [] for k in ("call", "row", "ep", "step", "x", "feet", "ground", "can_jump", "ah", "js", "k", "asc", "desc",
                       "g4", "ap4", "rbn4", "dK", "dG1", "rnd", "rec")}
pres = []
for call in range(6):
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    q = c["q4"].astype(np.float64)
    g = q.argmax(1)
    ap = q[:, [2, 4, 5, 7, 9]].max(1) - q[:, [0, 1, 3, 6, 8, 10, 11]].max(1)
    rbn = q[np.arange(len(q)), g] - q[:, 3]
    ep, st = tr["episode"], tr["step"]
    # k since the last recorded jump start (airborne in between)
    kk = np.full(len(ep), -1)
    last = None
    for i in range(len(ep)):
        if i == 0 or ep[i] != ep[i - 1] or st[i] != st[i - 1] + 1:
            last = None
        if z["jump_start"][i]:
            last = i
            kk[i] = 0
        elif last is not None:
            if z["on_ground"][i]:
                last = None
            else:
                kk[i] = i - last
    ft = z["mario_row_bottom"][rows]
    grd = z["on_ground"][rows].astype(bool) | ((ft >= 70) & (ft <= 74) & ~z["ascending"][rows].astype(bool))
    dK = np.full(len(rows), np.nan)
    dG = np.full(len(rows), np.nan)
    for p, i in enumerate(rows):
        k = tkey.get((call, int(i)))
        if k is not None:
            dK[p] = T["dK"][k]
            dG[p] = T["dG1"][k]
    for name, v in (("call", np.full(len(rows), call)), ("row", rows), ("ep", ep[rows]), ("step", st[rows]),
                    ("x", tr["x_before"][rows]), ("feet", ft), ("ground", grd), ("can_jump", z["can_jump"][rows]),
                    ("ah", z["a_held_prev"][rows]), ("js", z["jump_start"][rows]), ("k", kk[rows]),
                    ("asc", z["ascending"][rows]), ("desc", z["descending"][rows]), ("g4", g), ("ap4", ap),
                    ("rbn4", rbn), ("dK", dK), ("dG1", dG), ("rnd", tr["random"][rows]), ("rec", tr["action"][rows])):
        out[name].append(np.asarray(v))
    pres.append(c["pre"])
S = {k: np.concatenate(v) for k, v in out.items()}
S["pre"] = np.concatenate(pres)
hA = HA[S["g4"]]
S["TK"] = S["ground"] & (S["ah"] == 1) & hA & (S["dK"] > 0) & (S["dK"] <= 90) & (S["x"] >= 1560) & (S["x"] < 1700)
S["TOFF"] = S["can_jump"].astype(bool) & hA
S["K13"] = (S["k"] >= 1) & (S["k"] <= 3) & ~S["desc"].astype(bool) & hA
np.savez_compressed(HERE / "sets.npz", **S)
for n in ("TK", "TOFF", "K13"):
    print(n, int(S[n].sum()), "rows; by call", [int((S[n] & (S["call"] == c)).sum()) for c in range(6)])
tk = np.flatnonzero(S["TK"])
for p in tk:
    print(f"  TK c{S['call'][p]} e{S['ep'][p]:2d} s{S['step'][p]:4d} x{S['x'][p]:5d} ft{S['feet'][p]:3d} dK{S['dK'][p]:+5.0f} "
          f"g4 {S['g4'][p]:2d} ap4 {S['ap4'][p]:+6.2f} rbn4 {S['rbn4'][p]:6.2f}")
