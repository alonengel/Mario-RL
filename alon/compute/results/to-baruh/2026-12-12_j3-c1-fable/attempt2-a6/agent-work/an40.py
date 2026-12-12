import numpy as np, json, sys
CALL = sys.argv[1] if len(sys.argv) > 1 else "002"
t = np.load("log/calls/"+CALL+"/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]; H = t["hidden"]; P = t["picture"]
res = json.load(open("log/calls/"+CALL+"/result.json"))
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
for name, edge, lo, hi in (("pit1", 1104, 1020, 1100), ("pit2", 1376, 1300, 1372)):
    print(name, "per episode: mc | decisions as x/p/u0/dq/act from the last suppressed one")
    for e in res["episodes"]:
        m = np.flatnonzero((ep == e["episode"]) & (x >= lo) & (x <= hi))
        if m.size == 0: continue
        # last index where unit0 active
        act = [i for i in m if H[i, 0] > 0.05]
        if not act: print(f"  ep{e['episode']:2d}: unit never active"); continue
        j = act[-1]
        seq = [i for i in m if i >= j][:5]
        mcs = [pit_left(P[i]) - (edge - x[i]) / (256/84) for i in seq if pit_left(P[i]) >= 0]
        s = " ".join(f"{x[i]}/p{pit_left(P[i])}/{H[i,0]:.2f}/{dq[i]:+.1f}/{('J' if a[i] else 'o') if r[i] else a[i]}" for i in seq)
        print(f"  ep{e['episode']:2d} max{e['max_x']:5d} mc {np.mean(mcs):.1f}: {s}")
