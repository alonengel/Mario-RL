"""Extract every jump (take-off = state-table jump_start) in a call and relate it to the pipe ahead.
Writes jumps_CALL.npz (one entry per jump) and prints per-pipe tables.
Usage: python jumps.py CALL [--all]   (--all prints every jump, not only the ones that reach a pipe zone)

Definitions
- take-off row i: z['jump_start'][i] (on ground, A not held in the previous decision, A held now).
- flight: rows i+1 .. k where k is the first later row of the same episode with on_ground (the landing row),
  or the episode end.
- hold: number of consecutive decisions holding A starting at the take-off decision (n_hold >= 1).
  The release decision is row i + n_hold (the first that does not hold A), if it is inside the flight.
- apex: the smallest feet row (highest point) seen during the flight.
- pipe ahead: the first pipe whose left edge px satisfies x0 < px - 6 (Mario left of the blocking position),
  unless Mario is standing on top of a pipe (then the next pipe).
- outcome for that pipe: 'cleared' if some x in the flight (incl. landing row) > px - 8 (only possible above
  the pipe top), 'blocked' if the flight reaches x >= px - 18 but not beyond px - 8, 'short' if the flight never
  reaches px - 18, 'died' if the episode ends (died) during the flight before clearing.
"""
import sys
import numpy as np
from common import load, PIPES, SHORT, HOLDS_A, ROOT, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
show_all = "--all" in sys.argv
res, tr, z = load(call)
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"].astype(int), tr["action"], tr["random"]
n = len(ep)
holdsA = HOLDS_A[act]
rowB = z["mario_row_bottom"].astype(int)
ends = {r["episode"]: r["end"] for r in res["episodes"]}
PX = np.array([p[1] for p in PIPES])
TOP = {"p1": 61, "p2": 56, "p3": 50, "p4": 50}  # standing feet row on the pipe top

recs = []
for i in np.flatnonzero(z["jump_start"]):
    e = ep[i]
    # flight rows
    j = i + 1
    while j < n and ep[j] == e and st[j] == st[j - 1] + 1 and not z["on_ground"][j]:
        j += 1
    landed = j < n and ep[j] == e and st[j] == st[j - 1] + 1  # j is the landing row
    last = j if landed else j - 1  # last row of the flight that exists
    fl = np.arange(i, last + 1)
    # hold length
    h = 0
    while i + h <= last and holdsA[i + h]:
        h += 1
    rel = i + h if i + h <= last else -1
    # apex
    rows = rowB[fl]
    ok = rows >= 0
    apex_row = rows[ok].min() if ok.any() else -1
    apex_k = fl[ok][np.argmin(rows[ok])] if ok.any() else -1
    x0 = xb[i]
    row0 = rowB[i]
    # pipe ahead
    on_top = None
    for name, px, bx, hgt in PIPES:
        if px - 14 <= x0 <= px + 32 and row0 >= 0 and row0 <= TOP[name] + 2:
            on_top = px
    cand = [p for p in PIPES if x0 < p[1] - 6 and (on_top is None or p[1] > on_top)]
    pipe = cand[0] if cand else None
    xmax_fl = xb[fl].max()
    if landed:
        xland, rland = xb[j], rowB[j]
    else:
        xland, rland = -1, -1
    died_in_flight = (not landed) and ends[e] == "died"
    outcome = ""
    if pipe is not None:
        name, px, bx, hgt = pipe
        if xmax_fl > px - 8 or (landed and xland > px - 8):
            outcome = "cleared"
        elif died_in_flight:
            outcome = "died"
        elif xmax_fl >= px - 18:
            outcome = "blocked"
        else:
            outcome = "short"
    # random actions during the hold and at release
    rnd_hold = int(rnd[i:i + h].sum())
    rel_rand = bool(rnd[rel]) if rel >= 0 else False
    rel_apref = float(z["a_pref"][rel]) if rel >= 0 else np.nan
    rel_asc = bool(rel >= 0 and apex_k >= 0 and rel <= apex_k)  # released before (or at) the apex row
    recs.append(dict(i=i, ep=e, step=st[i], x0=x0, dx0=z["dx"][i], dxp=z["dx_prev"][i], row0=row0,
                     pipe=pipe[0] if pipe else "-", d=(pipe[1] - 14 - x0) if pipe else 999,
                     n_hold=h, rel=rel, rel_act=act[rel] if rel >= 0 else -1, rel_rand=rel_rand,
                     rel_apref=rel_apref, rel_asc=rel_asc, rnd_hold=rnd_hold,
                     apex_row=apex_row, rise=(row0 - apex_row) if apex_row >= 0 else -1,
                     flight=len(fl) - 1, landed=landed, xland=xland, rland=rland, xmax=xmax_fl,
                     outcome=outcome, a_pref0=float(z["a_pref"][i]), rand0=bool(rnd[i]),
                     act0=act[i]))

keys = list(recs[0].keys())
arr = {k: np.array([r[k] for r in recs]) for k in keys}
np.savez(HERE / f"jumps_{call:03d}.npz", **arr)
print("jumps:", len(recs))
for name, px, bx, hgt in PIPES:
    sel = [r for r in recs if r["pipe"] == name and (show_all or r["outcome"] in ("cleared", "blocked", "died")
                                                       or r["d"] < 60)]
    print(f"\n=== {name} (left edge {px}, block x {px-14}, {hgt} blocks) : {len(sel)} jumps shown ===")
    print("  ep step   x0  d  dx0 dxp row0 act0  hold rel(act,rand,a_pref,asc) apex rise  fl  xland rl  xmax outcome")
    for r in sel:
        relinfo = (f"{SHORT[r['rel_act']]:3s}{'*' if r['rel_rand'] else ' '} {r['rel_apref']:6.2f} {'asc' if r['rel_asc'] else 'dsc'}"
                   if r["rel"] >= 0 else "   (none)         ")
        print(f"  {r['ep']:2d} {r['step']:4d} {r['x0']:4d} {r['d']:3d} {r['dx0']:3.0f} {r['dxp']:3.0f} {r['row0']:3d} "
              f"{SHORT[r['act0']]:3s}{'*' if r['rand0'] else ' '} {r['n_hold']:3d} {r['rnd_hold']}r {relinfo} "
              f"{r['apex_row']:3d} {r['rise']:3d} {r['flight']:3d} {r['xland']:5d} {r['rland']:3d} {r['xmax']:4d} {r['outcome']}")
