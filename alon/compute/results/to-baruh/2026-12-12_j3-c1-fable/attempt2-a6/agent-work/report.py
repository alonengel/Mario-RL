"""python report.py CALL -> per-call summary: where games end, stuck decisions at pipes, screen offset at pit 1"""
import numpy as np, json, sys
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz"); res = json.load(open(f"log/calls/{call}/result.json"))
ep = t["episode"]; x = t["x_before"]; P = t["picture"]; a = t["action"]; r = t["random"]
mx = np.array([e["max_x"] for e in res["episodes"]])
print("call", call, "score", res["score"], "median", res["median"], "finished", res["finished_level"])
zones = [("goomba1 <330", 0, 330), ("pipe2-3 goomba 600-720", 600, 720), ("goombas 720-900", 720, 900), ("900-1100", 900, 1100), ("pit1 1100-1145", 1100, 1145),
         ("1145-1380", 1145, 1380), ("pit2 1380-1430", 1380, 1430), ("goombas 1430-1545", 1430, 1545), ("koopa 1545-1700", 1545, 1700),
         ("1700-1900", 1700, 1900), ("1900-2100", 1900, 2100), ("stairs1 2100-2330", 2100, 2330), ("pit3 2330-2500", 2330, 2500), (">2500", 2500, 9999)]
for name, lo, hi in zones:
    k = np.flatnonzero((mx >= lo) & (mx < hi))
    if k.size: print(f"  {name:26s} {k.size:2d} games: " + " ".join(f"{i}({mx[i]})" for i in k))
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
tot = np.zeros(4, int); long_ = np.zeros(4, int); mcs = []
for e in range(len(mx)):
    xs = x[ep == e]
    st = [int(((xs >= lo) & (xs <= hi)).sum()) for lo, hi in ((425, 437), (585, 597), (714, 725), (890, 900))]
    tot += np.array(st); long_ += np.array(st) >= 10
    k = np.flatnonzero((ep == e) & (x >= 1030) & (x <= 1060))
    mc = [pit_left(P[i]) - (1104 - x[i]) / (256/84) for i in k if pit_left(P[i]) >= 0]
    if mc: mcs.append(np.mean(mc))
print("  decisions spent at the foot of pipes 1-4:", tot.tolist(), " games with >=10 there:", long_.tolist())
mcs = np.array(mcs)
print(f"  Mario's screen column at pit 1: n {mcs.size}, <42: {(mcs < 42).sum()}, 42-43.5: {((mcs >= 42) & (mcs < 43.5)).sum()}, >=43.5: {(mcs >= 43.5).sum()}  (min {mcs.min():.1f} max {mcs.max():.1f})")
print("  decisions:", len(x), " jump fraction:", round(float(a.mean()), 3))
