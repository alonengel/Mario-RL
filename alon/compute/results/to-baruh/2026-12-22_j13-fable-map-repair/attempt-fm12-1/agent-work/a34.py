import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]; b8 = w0["8.bias"]
t, r = load("003"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]; x = t["x_before"]; ep = t["episode"]
# fatal states: first pass, row 8, x 568..577, greedy L+A
first = np.zeros(len(x), bool)
for e in range(30):
    idx = np.flatnonzero(ep==e); mx = -1
    for i in idx:
        if x[i] > mx: first[i] = True; mx = x[i]
fatal = first & (L["mr"]==8) & (x>=566) & (x<=578) & (q.argmax(1)==7)
print("fatal states:", [(int(ep[i]), int(x[i])) for i in np.flatnonzero(fatal)])
for tgt, name in ((1,"R"),(0,"noop")):
    d = W8[7] - W8[tgt]
    C = H * d[None,:]
    cf = C[fatal].mean(0)
    # everywhere else: when L+A is the greedy choice, and overall mean |contribution|
    other7 = (q.argmax(1)==7) & ~fatal
    order = np.argsort(-cf)[:14]
    print(f"\ncontributions to Q[L+A]-Q[{name}] (bias diff {b8[7]-b8[tgt]:+.3f}); margin in fatal states: {(q[fatal,7]-q[fatal,tgt]).mean():+.2f}")
    print("unit | weight diff | act in fatal states | contribution fatal | mean act elsewhere when L+A chosen | frac active overall | mean act overall")
    for h in order:
        print(f"{h:4d} | {d[h]:+.3f} | {H[fatal,h].mean():6.2f} | {cf[h]:+6.2f} | {H[other7,h].mean():6.2f} | {(H[:,h]>0.1).mean():.3f} | {H[:,h].mean():.2f}")
