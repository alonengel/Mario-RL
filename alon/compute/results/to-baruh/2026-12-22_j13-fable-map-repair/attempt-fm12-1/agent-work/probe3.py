import sys; sys.path.insert(0,"work")
from lib import *; from probe import scene, F_of
# channel responses near a cell p for: static Mario (4 frames), ghost (frames 0-2 only), ghost1 (frame 2 only... i.e. left 1 decision ago),
# ghost0 (frame 0 only), new-only (frame 3 only), empty
res = {k: [] for k in ("static","ghost012","ghost2","ghost0","ghost01","new","empty")}
for r in range(2, 11):
    for c in range(3, 10):
        far = (r, c+5) if c+5 < 16 else (r, c-5)
        sc = {"static": scene([(r,c)]*4), "ghost012": scene([(r,c)]*3+[None]), "ghost2": scene([None,None,(r,c),None]),
              "ghost0": scene([(r,c),None,None,None]), "ghost01": scene([(r,c),(r,c),None,None]), "new": scene([None]*3+[(r,c)]), "empty": scene([None]*4)}
        ii = [k for k in range(7) if abs(2*k-r)<=1]; jj = [k for k in range(8) if abs(2*k-c)<=1]
        for k, s in sc.items():
            f = F_of([s])[0]
            res[k].append(f[:, ii][:, :, jj].sum(axis=(1,2)))
R = {k: np.array(v) for k, v in res.items()}     # (positions, 64)
print("ch | mean local response: static ghost012 ghost01 ghost0 ghost2 new empty | min over positions of ghost012, max of static, max of empty, max of new")
order = np.argsort(-(R["ghost012"].mean(0) - np.maximum(R["static"].mean(0), R["empty"].mean(0))))
for k in order[:25]:
    print(f"{k:2d} | " + " ".join(f"{R[n][:,k].mean():6.2f}" for n in ("static","ghost012","ghost01","ghost0","ghost2","new","empty")) + f" | {R['ghost012'][:,k].min():6.2f} {R['static'][:,k].max():6.2f} {R['empty'][:,k].max():6.2f} {R['new'][:,k].max():6.2f}")
