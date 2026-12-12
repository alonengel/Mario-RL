import numpy as np, json, sys
sys.path.insert(0, "work")
from goomba_det import goomba_cols
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz"); res = json.load(open(f"log/calls/{call}/result.json"))
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]; P = t["picture"]; H = t["hidden"]
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
print("x~1500: per game: mc (from pit 2), first press after the pit-behind unit fades: x / pit-left col / goomba cols / dq ; outcome")
for e in res["episodes"]:
    m = np.flatnonzero((ep == e["episode"]) & (x >= 1440) & (x <= 1500))
    if m.size == 0: continue
    mcs = [pit_left(P[i]) - (1376 - x[i]) / (256/84) for i in m if pit_left(P[i]) >= 0 and x[i] < 1470]
    seq = []
    for i in m:
        if x[i] < 1462: continue
        act = ("J" if a[i] else "o") if r[i] else str(a[i])
        seq.append(f"{x[i]}/p{pit_left(P[i])}/u{H[i,1]:.1f}/{q[i,1]-q[i,0]:+.1f}/{act}")
    print(f"  ep{e['episode']:2d} max{e['max_x']:5d} mc {np.mean(mcs) if mcs else float('nan'):.1f}: " + " ".join(seq[:6]))
