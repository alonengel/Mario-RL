# Offline check of an output-layer (Linear 9) edit on the recorded states of a call (no game is played).
import numpy as np, sys
np.set_printoptions(precision=2, suppress=True, linewidth=250)
def load(call="000"):
    t = np.load("log/calls/%s/trace.npz"%call)
    return dict(ep=t["episode"], st=t["step"], x=t["x_before"], q=t["q"], a=t["action"], rnd=t["random"], h=t["hidden"].astype(np.float32))
def report(T, W9new, b9new, W9old, b9old, label="", extra_h=None, extra_W=None, verbose=True):
    """extra_h: (N, m) activations of new hidden units; extra_W: (12, m) their output weights"""
    ep, st, x, q, a, rnd, h = [T[k] for k in ("ep","st","x","q","a","rnd","h")]
    q0 = h @ W9old.T + b9old; a0 = q0.argmax(1)
    q2 = h @ W9new.T + b9new
    if extra_h is not None: q2 = q2 + extra_h @ extra_W.T
    a2 = q2.argmax(1)
    qm = q.mean(1); M = qm > 20; S = h[:,349] > 5
    Aset = np.array([a_ in (2,4,5,7,9) for a_ in range(12)])
    Rset = np.array([a_ in (1,2,3,4) for a_ in range(12)])
    ch = (a2!=a0)
    print("== %s: changed argmax in %d of %d | M-regime (meanQ>20): %d of %d (%.1f%%) | S (h349>5): %d of %d" % (label, ch.sum(), len(a0), (ch&M).sum(), M.sum(), 100*(ch&M).sum()/M.sum(), (ch&S).sum(), S.sum()))
    chM = np.flatnonzero(ch & M)
    pairs = {}
    for i in chM: pairs[(int(a0[i]), int(a2[i]))] = pairs.get((int(a0[i]), int(a2[i])),0)+1
    print("   M changes (old->new: n):", sorted(pairs.items(), key=lambda v:-v[1])[:14])
    lost = [i for i in chM if Aset[a0[i]] and not Aset[a2[i]]]
    gain = [i for i in chM if not Aset[a0[i]] and Aset[a2[i]]]
    lostR = [i for i in chM if Rset[a0[i]] and not Rset[a2[i]]]
    print("   M flips A->nonA: %d, nonA->A: %d, right->nonright: %d" % (len(lost), len(gain), len(lostR)))
    print("   new action hist in S states:", np.bincount(a2[S], minlength=12), " old:", np.bincount(a0[S], minlength=12))
    if verbose:
        for i in lost[:40]:
            print("      A->nonA ep%2d s%4d x%5d old %d new %d  h349 %.1f h463 %.1f  q0[4]-q0[3] %.2f" % (ep[i], st[i], x[i], a0[i], a2[i], h[i,349], h[i,463], q0[i,4]-q0[i,3]))
    return q2, a2, a0
def seq(T, a2, E, s0, s1):
    ep, st, x, a = T["ep"], T["st"], T["x"], T["a"]
    m = np.flatnonzero((ep==E)&(st>=s0)&(st<s1))
    print("   ep%2d s%d-%d x %s\n        old %s\n        new %s" % (E, s0, s1, x[m], a[m], a2[m]))
SEQS = [(3,70,80),(1,80,86),(13,76,84),(18,67,77),(24,83,93),(5,103,112),(22,139,150),(5,134,165),(24,160,208),(18,100,116),(17,300,322),(9,79,90),(20,104,112),(12,212,224),(26,177,190),(2,296,308),(3,108,130),
        (5,180,186),(5,210,232),(17,249,258),(21,150,160),(24,284,294),(6,174,186),(12,148,160),(12,60,68),(23,49,58),(21,70,76)]
