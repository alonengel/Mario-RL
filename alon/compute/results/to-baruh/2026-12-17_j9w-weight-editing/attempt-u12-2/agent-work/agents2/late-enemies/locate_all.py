"""Run the locator over every decision of calls 0-2; save work/agents2/late-enemies/loc_CALL.npz with
cam, mc0, mc1 (Mario's predicted cols), mtop, mbot (detected rows, -1 if none), ng and g (up to 4 goomba boxes)."""
import numpy as np

from common import ROOT, rows_of, trace
from locate import locate_episode

OUT = ROOT / "work" / "agents2" / "late-enemies"
for call in (0, 1, 2):
    t = trace(call)
    N = len(t["episode"])
    cam = np.zeros(N)
    mc = np.zeros((N, 2))
    mr = -np.ones((N, 2), int)
    g = -np.ones((N, 4, 2), int)
    ng = np.zeros(N, int)
    for e in np.unique(t["episode"]):
        rows = rows_of(t, e)
        loc = locate_episode(t, rows)
        for L in loc:
            i = L["i"]
            cam[i] = L["cam"]
            mc[i] = L["mc"]
            if L["mr"] is not None:
                mr[i] = L["mr"][:2]
            gg = L["g"][:4]
            ng[i] = len(L["g"])
            for k, b in enumerate(gg):
                g[i, k] = b
    np.savez(OUT / f"loc_{call}.npz", cam=cam, mc=mc, mr=mr, g=g, ng=ng)
    print("call", call, "frames", N, "with goombas", (ng > 0).sum())
