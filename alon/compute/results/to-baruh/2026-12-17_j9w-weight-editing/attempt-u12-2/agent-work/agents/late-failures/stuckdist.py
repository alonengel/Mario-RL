"""Distribution of stuck-unit activations by Q level and region; to find a threshold separating deep-stuck states."""
import numpy as np

from common import load

d = load()
ep, x, q, act, rnd, H, rmax = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["rmax"]
mq = q.max(1)
regions = {"x<400": x < 400, "pipe1 400-470": (x >= 400) & (x < 470), "470-600": (x >= 470) & (x < 600),
           "600-660": (x >= 600) & (x < 660), "660-730": (x >= 660) & (x < 730), "730-840": (x >= 730) & (x < 840),
           "840-905": (x >= 840) & (x < 905), ">=905": x >= 905}
qbins = {"Q<5": mq < 5, "5-15": (mq >= 5) & (mq < 15), "15-40": (mq >= 15) & (mq < 40), "40-70": (mq >= 40) & (mq < 70), ">70": mq >= 70}
for u in (349, 322, 367, 379, 432):
    print(f"\n=== unit {u}: median / p10 / p90 activation (n)")
    print("              " + "".join(f"{k:>22s}" for k in qbins))
    for rn, rm in regions.items():
        cells = []
        for qn, qm in qbins.items():
            m = rm & qm
            if m.sum() >= 3:
                v = H[m, u]
                cells.append(f"{np.median(v):5.1f}/{np.percentile(v,10):4.1f}/{np.percentile(v,90):4.1f}({m.sum():4d})")
            else:
                cells.append(" " * 22)
        print(f"{rn:14s}" + "".join(f"{c:>22s}" for c in cells))
