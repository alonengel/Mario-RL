"""Handle scan for the far F2 deaths. Is any unit's pre-activation higher at the far A-held landings (or at the last
falling decision before them) than at every row where A must be pressed or held?
Targets (call, game, step):
  LAND: c0 e2 s412, c2 e21 s218, c2 e24 s364, c4 e4 s198, c4 e24 s342   (A-held landing, network wants A on the ground)
  FALL: c0 e2 s411, c2 e21 s217, c2 e24 s363, c4 e4 s197, c4 e24 s341   (the last falling decision before them)
Protected rows (all calls 0-4, non-random recorded actions):
  JS  = jump starts (state table jump_start)
  K1  = the next decision after a JS row if it still holds A;  K2 = the one after that if still holding
  FJS = far jump starts and holds (x >= 1424) of these (subset; listed separately)
Per unit: min over targets, max over JS/K1/K2, max over all non-target rows, count of protected rows above the target min.
Usage: python work/analysis/far/f08_scan.py > work/analysis/far/out_f08_scan.txt
"""
import numpy as np
from farlib import load, HERE

LAND = [(0, 2, 412), (2, 21, 218), (2, 24, 364), (4, 4, 198), (4, 24, 342)]
FALL = [(0, 2, 411), (2, 21, 217), (2, 24, 363), (4, 4, 197), (4, 24, 341)]
pre_all, tagset, xs, keys = [], [], [], []
for call in range(5):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache3_{call:03d}.npz"))
    rows = c["rows"]
    pre_all.append(c["pre"])
    js = z["jump_start"][rows].astype(bool) & ~tr["random"][rows]
    n = len(tr["episode"])
    nxt = np.full(n, -1)
    same = (tr["episode"][1:] == tr["episode"][:-1]) & (tr["step"][1:] == tr["step"][:-1] + 1)
    nxt[:-1][same] = np.arange(1, n)[same]
    k1 = np.zeros(n, bool)
    k2 = np.zeros(n, bool)
    for i in np.flatnonzero(z["jump_start"].astype(bool) & ~tr["random"]):
        j = nxt[i]
        if j >= 0 and z["holds_A"][j] and not tr["random"][j]:
            k1[j] = True
            j2 = nxt[j]
            if j2 >= 0 and z["holds_A"][j2] and not tr["random"][j2]:
                k2[j2] = True
    t = np.zeros(len(rows), np.int8)  # 0 other, 1 JS, 2 K1, 3 K2, 4 LAND, 5 FALL
    t[js] = 1
    t[k1[rows]] = 2
    t[k2[rows]] = 3
    for (cc, e, s) in LAND:
        if cc == call:
            t[(tr["episode"][rows] == e) & (tr["step"][rows] == s)] = 4
    for (cc, e, s) in FALL:
        if cc == call:
            t[(tr["episode"][rows] == e) & (tr["step"][rows] == s)] = 5
    tagset.append(t)
    xs.append(tr["x_before"][rows])
pre = np.concatenate(pre_all)
t = np.concatenate(tagset)
x = np.concatenate(xs)
print(f"rows {len(t)}; JS {np.sum(t == 1)}, K1 {np.sum(t == 2)}, K2 {np.sum(t == 3)}, LAND {np.sum(t == 4)}, "
      f"FALL {np.sum(t == 5)}; far JS/K1/K2 (x>=1424) {np.sum((t >= 1) & (t <= 3) & (x >= 1424))}")
prot = (t >= 1) & (t <= 3)
other = t == 0
for name, code in (("LAND", 4), ("FALL", 5)):
    tg = pre[t == code]
    tmin = tg.min(0)
    tmed = np.median(tg, 0)
    pmax = pre[prot].max(0)
    fpmax = pre[prot & (x >= 1424)].max(0)
    omax = pre[other].max(0)
    nabove = (pre[prot] > tmin[None, :]).sum(0)
    nabove_o = (pre[other] > tmin[None, :]).sum(0)
    live = pre.max(0) > 0
    order = np.argsort(-(tmin - pmax))
    print(f"\n=== targets {name}: units sorted by (target min - max over protected JS/K1/K2), live units only ===")
    print("unit   tmin   tmed   pmax(JS/K1/K2) farPmax  omax(other)  #prot>tmin  #other>tmin  target values")
    k = 0
    for u in order:
        if not live[u]:
            continue
        print(f"{u:4d} {tmin[u]:6.1f} {tmed[u]:6.1f} {pmax[u]:8.1f} {fpmax[u]:8.1f} {omax[u]:8.1f} {nabove[u]:8d} "
              f"{nabove_o[u]:8d}   " + " ".join(f"{v:.1f}" for v in tg[:, u]))
        k += 1
        if k >= 15:
            break
    # also: units with the best fraction of targets above the protected max (live units only)
    frac = np.where(live, (tg > pmax[None, :]).mean(0), -1)
    best = np.argsort(-frac)[:8]
    print("live units, best fraction of targets above the protected max: "
          + ", ".join(f"u{u} {frac[u]:.2f}" for u in best))
    # far-only comparison: target min against the max over the FAR jump starts / holds only
    fo = np.argsort(-np.where(live, tmin - fpmax, -1e9))[:8]
    print("live units, best (target min - max over far JS/K1/K2 only): "
          + ", ".join(f"u{u} {tmin[u] - fpmax[u]:+.1f} (tmin {tmin[u]:.1f}, far max {fpmax[u]:.1f}, "
                      f"all-call max {pmax[u]:.1f})" for u in fo))
