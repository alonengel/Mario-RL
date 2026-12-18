import numpy as np, sys
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz"))
units = [349, 463, 267, 471, 313, 102, 79, 322, 367, 137, 432, 244, 335, 379]
for call in ("000", "001"):
    z = np.load("work/feat_%s.npz"%call); feats = z["feats"].astype(np.float32)
    pre = feats @ w["7.weight"][units].T + w["7.bias"][units]
    np.savez("work/pre2_%s.npz"%call, pre=pre.astype(np.float32), units=np.array(units), valid=z["valid"])
    t = np.load("log/calls/%s/trace.npz"%call)
    q = t["q"]; h = t["hidden"].astype(np.float32); valid = z["valid"]
    P = {u: pre[:,i] for i,u in enumerate(units)}
    hop = valid & (h[:,349] > 10) & (np.abs(q).max(1) < 8)          # hopeless: stuck regime
    app = valid & (h[:,349] > 3) & (q.max(1) > 15)                    # approach with prospects
    print("call", call, "hopeless states", hop.sum(), " approach states", app.sum())
    for u in (267, 471, 313, 102, 79):
        print("   pre%d  hopeless pct %s | approach pct %s" % (u, np.percentile(P[u][hop],[1,10,50,90,99]), np.percentile(P[u][app],[1,10,50,90,99])))
    sm = P[267]+P[471]
    print("   pre267+pre471 hopeless pct", np.percentile(sm[hop],[1,10,50,90,99]), "| approach pct", np.percentile(sm[app],[1,10,50,90,99]))
    print("   pre349 approach pct", np.percentile(P[349][app],[1,10,50,90,99]))
