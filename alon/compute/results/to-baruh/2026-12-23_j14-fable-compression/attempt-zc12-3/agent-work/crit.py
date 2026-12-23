import sys, numpy as np, importlib
sys.path.insert(0, "work")
from route import *
Sd, Cd, Xd, EPd = load_frames([0, 1, 2, 3])
for name in sys.argv[1:]:
    mk = importlib.import_module(name)
    S0, C0, X0, EP0 = load_frames(mk.CALLS)
    w, lms = mk.design(S0, C0, EP0)
    q, h2 = mlp(w, Cd); act = q.argmax(1)
    def games(m): return "%d/%d" % (len([e for e in np.unique(EPd[m]) if (act[m & (EPd == e)] == 4).any()]), len(np.unique(EPd[m])))
    print(name, "| games with an unwanted A: start run 58..138:", games((Sd >= 58) & (Sd < 138)), "| before pipe 2 foot 440..462:", games((Sd >= 440) & (Sd < 462)),
          "| pipe-2 landing 545..558:", games((Sd >= 545) & (Sd < 558)), "| before pipe 4 748..760:", games((Sd >= 748) & (Sd < 760)),
          "| before pit 1 893..914:", games((Sd >= 893) & (Sd < 914)), "| before pit 2 1180..1200:", games((Sd >= 1180) & (Sd < 1200)), "| before 1374: 1350..1370:", games((Sd >= 1350) & (Sd < 1370)))
    m = (Xd >= 2222) & (Xd <= 2227); print("     stuck in the gap: A in", (act[m] == 4).sum(), "of", m.sum(), end="; ")
    for xs in (2130, 2162, 2354, 2386, 2402):
        m = (Xd >= xs - 2) & (Xd <= xs + 1)
        if m.sum(): print(f"x={xs}: A {(act[m]==4).sum()}/{m.sum()}", end="; ")
    print()
