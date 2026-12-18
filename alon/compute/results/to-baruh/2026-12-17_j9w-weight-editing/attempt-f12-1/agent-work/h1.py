# Offline check of the "let go of A when danger begins" reflex (new hidden units built from units 122 and 132).
import numpy as np, sys, json
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz")); W7 = w["7.weight"]; b7 = w["7.bias"]
g, lo, M, kap, hi, G1, G2, G3 = 3.0, 10.0, 12.0, 0.45, 22.5, float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
def units(feats):
    p122 = feats @ W7[122] + b7[122]; p132 = feats @ W7[132] + b7[132]
    ind = np.maximum(g*(p122-lo),0) - np.maximum(g*(p122-lo)-M,0)     # 0..M : danger present
    late = np.maximum(kap*p122 - p132, 0)                              # value units collapsed
    high = np.maximum(p122 - hi, 0)                                    # goomba very close
    return p122, p132, ind, late, high
for call, netfile in (("000","base.npz"), ("002","work/try2.npz")):
    net = dict(np.load(netfile)); W9 = net["9.weight"]; b9 = net["9.bias"]
    t = np.load("log/calls/%s/trace.npz"%call); z = np.load("work/feat_%s.npz"%call)
    feats = z["feats"].astype(np.float32); valid = z["valid"]
    ep, st, x, a, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
    h = t["hidden"].astype(np.float32); q0 = h @ W9.T + b9; a0 = q0.argmax(1)
    p122, p132, ind, late, high = units(feats)
    bias = (G1/ M)*ind*M/ M * 1.0  # placeholder to keep shapes
    bias = G1*ind/M - G2*late - G3*high          # bias on action 3; equals G1 when danger present and neither late nor high
    q1 = q0.copy(); q1[:,3] += bias; a1 = q1.argmax(1)
    ch = valid & (a1 != a0)
    print("== call %s (%s): changed %d of %d valid states; by x-bin(50): %s" % (call, netfile, ch.sum(), valid.sum(), dict(zip(*np.unique(x[ch]//50*50, return_counts=True)))))
    pairs = {}
    for i in np.flatnonzero(ch): pairs[(int(a0[i]), int(a1[i]))] = pairs.get((int(a0[i]), int(a1[i])),0)+1
    print("   changes old->new:", sorted(pairs.items(), key=lambda v:-v[1])[:10])
    res = json.load(open("log/calls/%s/result.json"%call))["episodes"]
    for r in res:
        E = r["episode"]
        m = np.flatnonzero((ep==E)&(x>=240)&(x<=312)&valid)
        if r["max_x"] < 330:
            print("   ep%2d DIED | x %s | old %s | new %s | p122 %s | p132 %s | bias %s" % (E, x[m], a0[m], a1[m], p122[m].round(0), p132[m].round(0), bias[m].round(1)))
    # survivors: any change in x 200-330 ?
    sv = [r["episode"] for r in res if r["max_x"] >= 330]
    m = ch & np.isin(ep, sv) & (x>=200) & (x<=340)
    print("   survivors: changed decisions in x 200-340:", m.sum(), [(int(ep[i]), int(x[i]), int(a0[i]), int(a1[i]), round(float(p122[i]),0), round(float(bias[i]),1), round(float(np.sort(q0[i])[-1]-q0[i,3]),1)) for i in np.flatnonzero(m)][:20])
