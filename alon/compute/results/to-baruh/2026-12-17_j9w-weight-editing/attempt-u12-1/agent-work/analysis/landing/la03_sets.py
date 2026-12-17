"""Situation sets over all valid rows of calls 0-4 (pooled), for the landing-detector analysis.

Sets (state tables + events.npz of la02):
  LAND     touchdown rows (one per landing event)                   LAND_AH / LAND_AR split by a_held_prev
  PRE      the last airborne decision before a touchdown (descending or apex)
  POST1    the decision after a touchdown, on the ground, no jump started at the touchdown
  POST2    two decisions after a touchdown, on the ground, no jump started at the touchdown or POST1
  K1,K2,K3 1, 2, 3 decisions after a jump start (airborne)
  RUN      on the ground, >= 3 decisions since the last touchdown, not a jump start
  FALL     descending rows that are not PRE
  APEXR    other airborne rows (rising beyond K3, apex)
  STUCK    max Q < 5 under the network that played (state table stuck_q) - excluded from all other sets
Feet level: ground = feet row 69-74 at the row (for LAND/POST/RUN) ; for K1..K3 and PRE the take-off / landing
surface is used (feet row of the jump start row / of the touchdown row).
Writes sets.npz: per pooled valid row: call, k (index in the call's valid rows), ep, step, x, zone, ft, set code, level
(0 ground, 1 raised surface), ahp (A held in the previous decision), ap3, g3 (try3), stuck, mcol (Mario column, picture
coords; detected or predicted), screen_x, rnd.
Usage: python work/analysis/landing/la03_sets.py"""
import numpy as np

from lalib import HERE, load, HA, CALLS, ZNAMES

SETS = ["NONE", "LAND", "PRE", "POST1", "POST2", "K1", "K2", "K3", "RUN", "FALL", "APEXR", "STUCK"]
E = dict(np.load(HERE / "events.npz", allow_pickle=True))
cols = {k: [] for k in ("call", "k", "ep", "step", "x", "zone", "ft", "set", "level", "ahp", "ap3", "g3", "stuck", "mcol",
                        "screen_x", "rnd", "dy", "evcls", "land_ft", "since_td", "since_js")}
for call in CALLS:
    d = load(call)
    z = d["z_all"]
    tr = d["tr"]
    n_all = len(tr["episode"])
    vk = np.full(n_all, -1)
    vk[d["rows"]] = np.arange(len(d["rows"]))
    ep, st = tr["episode"], tr["step"]
    prev = np.full(n_all, -1)
    for i in range(1, n_all):
        if ep[i - 1] == ep[i] and st[i - 1] == st[i] - 1:
            prev[i] = i - 1
    nxt = np.full(n_all, -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    og = z["on_ground"].astype(bool)
    air = z["airborne"].astype(bool)
    desc = z["descending"].astype(bool)
    js = z["jump_start"].astype(bool)
    ft = z["mario_row_bottom"]
    stuck = z["stuck_q"].astype(bool)
    code = np.zeros(n_all, np.int64)
    level = np.full(n_all, -1)
    evc = np.full(n_all, "", dtype=object)
    land_ft = np.full(n_all, -1)
    m = E["call"] == call
    td_rows = E["trace_row"][m]
    td_cls = E["cls"][m]
    is_td = np.zeros(n_all, bool)
    is_td[td_rows] = True
    # since last touchdown / jump start
    since_td = np.full(n_all, 999)
    since_js = np.full(n_all, 999)
    for i in range(n_all):
        p = prev[i]
        if p >= 0:
            since_td[i] = 0 if is_td[i] else min(since_td[p] + 1, 999)
            since_js[i] = 0 if js[i] else min(since_js[p] + 1, 999)
        else:
            since_td[i] = 0 if is_td[i] else 999
            since_js[i] = 0 if js[i] else 999
    for r, c in zip(td_rows, td_cls):
        code[r] = SETS.index("LAND")
        evc[r] = c
        land_ft[r] = ft[r]
        level[r] = 0 if 69 <= ft[r] <= 74 else 1
        p = prev[r]
        if p >= 0 and air[p] and code[p] == 0:
            code[p] = SETS.index("PRE")
            evc[p] = c
            land_ft[p] = ft[r]
            level[p] = level[r]
        n1 = nxt[r]
        if n1 >= 0 and og[n1] and not js[r] and code[n1] == 0:
            code[n1] = SETS.index("POST1")
            evc[n1] = c
            level[n1] = 0 if 69 <= ft[n1] <= 74 else 1
            n2 = nxt[n1]
            if n2 >= 0 and og[n2] and not js[n1] and code[n2] == 0:
                code[n2] = SETS.index("POST2")
                evc[n2] = c
                level[n2] = 0 if 69 <= ft[n2] <= 74 else 1
    for j in np.flatnonzero(js):
        lv = 0 if 69 <= ft[j] <= 74 else 1
        a = j
        for kk, nm in ((1, "K1"), (2, "K2"), (3, "K3")):
            a = nxt[a]
            if a < 0 or not air[a]:
                break
            if code[a] == 0:
                code[a] = SETS.index(nm)
                level[a] = lv
                land_ft[a] = ft[j]
    for i in range(n_all):
        if code[i] != 0:
            continue
        if og[i] and since_td[i] >= 3 and not js[i]:
            code[i] = SETS.index("RUN")
            level[i] = 0 if 69 <= ft[i] <= 74 else 1
        elif air[i] and desc[i]:
            code[i] = SETS.index("FALL")
        elif air[i]:
            code[i] = SETS.index("APEXR")
    code[stuck] = SETS.index("STUCK")
    Q3 = d["Q3"].astype(np.float64)
    ap3 = Q3[:, HA].max(1) - Q3[:, ~HA].max(1)
    rows = d["rows"]
    mcol = np.where(np.isfinite(z["mario_col"]), z["mario_col"], z["mario_col_pred"])
    cols["call"].append(np.full(len(rows), call))
    cols["k"].append(np.arange(len(rows)))
    cols["ep"].append(ep[rows])
    cols["step"].append(st[rows])
    cols["x"].append(tr["x_before"][rows])
    cols["zone"].append(d["zone"])
    cols["ft"].append(ft[rows])
    cols["set"].append(code[rows])
    cols["level"].append(level[rows])
    cols["ahp"].append(z["a_held_prev"][rows])
    cols["ap3"].append(ap3)
    cols["g3"].append(Q3.argmax(1))
    cols["stuck"].append(stuck[rows])
    cols["mcol"].append(mcol[rows])
    cols["screen_x"].append(z["mario_screen_x"][rows])
    cols["rnd"].append(tr["random"][rows])
    cols["dy"].append(z["dy"][rows])
    cols["evcls"].append(evc[rows].astype(str))
    cols["land_ft"].append(land_ft[rows])
    cols["since_td"].append(since_td[rows])
    cols["since_js"].append(since_js[rows])
S = {k: np.concatenate(v) for k, v in cols.items()}
S["SETS"] = np.array(SETS)
np.savez_compressed(HERE / "sets.npz", **S)
print(f"pooled valid rows: {len(S['call'])}")
print("set counts (all levels / ground level):")
for i, nm in enumerate(SETS):
    m = S["set"] == i
    print(f"  {nm:6s} {m.sum():6d} / {(m & (S['level'] == 0)).sum():6d}   by call: " +
          " ".join(str(int((m & (S['call'] == c)).sum())) for c in CALLS))
print("LAND by zone, ground level (AH / AR):")
for zi, zn in enumerate(ZNAMES):
    m = (S["set"] == 1) & (S["zone"] == zi) & (S["level"] == 0)
    if m.any():
        print(f"  {zn:8s} {(m & (S['ahp'] == 1)).sum():4d} / {(m & (S['ahp'] == 0)).sum():4d}")
