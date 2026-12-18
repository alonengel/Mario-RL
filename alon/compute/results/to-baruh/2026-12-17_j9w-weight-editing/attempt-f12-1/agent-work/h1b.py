# Offline check of the goomba reflex: let go of A when danger begins, press right+A+B when it is late / very close.
import numpy as np, sys, json
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz")); W7 = w["7.weight"]; b7 = w["7.bias"]
P = dict(g=3.0, lo=10.0, M=12.0, kap=2.0, th=40.0, hi=22.5, G1=7.5, G2=2.0, G3=4.0, G4=1.0, G5=2.0)
for kv in sys.argv[1:]:
    k, v = kv.split("="); P[k] = float(v)
def units(feats):
    p122 = feats @ W7[122] + b7[122]; p132 = feats @ W7[132] + b7[132]
    ind = np.maximum(P["g"]*(p122-P["lo"]),0) - np.maximum(P["g"]*(p122-P["lo"])-P["M"],0)
    late = np.maximum(P["kap"]*p122 - p132 - P["th"], 0)
    high = np.maximum(p122 - P["hi"], 0)
    return p122, p132, ind, late, high
print(P)
for call, netfile in (("000","base.npz"), ("001","work/try1.npz"), ("002","work/try2.npz")):
    net = dict(np.load(netfile)); W9 = net["9.weight"]; b9 = net["9.bias"]
    t = np.load("log/calls/%s/trace.npz"%call); z = np.load("work/feat_%s.npz"%call)
    feats = z["feats"].astype(np.float32); valid = z["valid"]
    ep, st, x, a, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
    h = t["hidden"].astype(np.float32); q0 = h @ W9.T + b9; a0 = q0.argmax(1)
    p122, p132, ind, late, high = units(feats)
    q1 = q0.copy()
    q1[:,3] += P["G1"]*ind/P["M"] - P["G2"]*late - P["G3"]*high
    q1[:,4] += P["G4"]*late + P["G5"]*high
    a1 = q1.argmax(1)
    ch = valid & (a1 != a0)
    pairs = {}
    for i in np.flatnonzero(ch): pairs[(int(a0[i]), int(a1[i]))] = pairs.get((int(a0[i]), int(a1[i])),0)+1
    print("== call %s: changed %d of %d; x-bins(100) %s; old->new %s" % (call, ch.sum(), valid.sum(), dict(zip(*np.unique(x[ch]//100*100, return_counts=True))), sorted(pairs.items(), key=lambda v:-v[1])[:8]))
    print("   late>0: %d states, of which p122<=5: %d ; x-bins %s" % ((valid&(late>0)).sum(), (valid&(late>0)&(p122<=5)).sum(), dict(zip(*np.unique(x[valid&(late>0)]//100*100, return_counts=True)))))
    res = json.load(open("log/calls/%s/result.json"%call))["episodes"]
    for r in res:
        E = r["episode"]; m_all = np.flatnonzero((ep==E)&valid)
        if len(m_all)==0: continue
        xd = x[m_all][-1]
        # show the approach to any place where p122 got above 10 in the last 12 decisions, or goomba-1 deaths
        last = m_all[-10:]
        if (p122[last] > 10).any() or (call=="000" and r["max_x"]<330):
            print("   ep%2d end x %4d | x %s | old %s | new %s | p122 %s | p132 %s" % (E, r["max_x"], x[last], a0[last], a1[last], p122[last].round(0), p132[last].round(0)))
    if call == "000":
        sv = [r["episode"] for r in res if r["max_x"] >= 330]
        m = ch & np.isin(ep, sv) & (x>=200) & (x<=340)
        print("   survivors of goomba 1: changed decisions in x 200-340:", m.sum())
