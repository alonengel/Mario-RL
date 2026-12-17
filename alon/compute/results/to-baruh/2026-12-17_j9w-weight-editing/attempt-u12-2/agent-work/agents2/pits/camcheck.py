"""Camera calibration in the pit region: find visible pit edges in the ground rows and compare with x-based estimates."""
import numpy as np

from common import trace

COLPX = 256.0 / 84.0
SKY = 137


def pit_runs(p):
    """Runs of picture columns whose ground rows (74..83) are all sky -> list of (c0, c1)."""
    g = p[74:84].astype(int)
    sky = (np.abs(g - SKY) <= 3).all(0)
    runs = []
    c = 0
    while c < 84:
        if sky[c]:
            c0 = c
            while c < 84 and sky[c]:
                c += 1
            runs.append((c0, c - 1))
        else:
            c += 1
    return runs


if __name__ == "__main__":
    for call in (0, 1, 2):
        t = trace(call)
        ep, x, pic = t["episode"], t["x_before"], t["picture"]
        cm = np.zeros(len(x))
        for e in np.unique(ep):
            m = np.flatnonzero(ep == e)
            cm[m] = np.maximum.accumulate(x[m])
        rows = []
        for i in np.flatnonzero((x > 900) & (x < 1500)):
            runs = pit_runs(pic[i])
            for (c0, c1) in runs:
                w = c1 - c0 + 1
                # which pit? width 32 px ~ 10.5 cols, 48 px ~ 15.75 cols; edges at screen borders are partial
                if c0 > 0 and c1 < 83:
                    if 9 <= w <= 12:
                        lvl = 1104
                    elif 14 <= w <= 17:
                        lvl = 1376
                    else:
                        continue
                    cam = lvl - c0 * COLPX
                    rows.append((call, ep[i], x[i], cm[i], cam, w))
        r = np.array(rows, float)
        d1 = r[:, 4] - (r[:, 2] - 112)
        d2 = r[:, 4] - (r[:, 3] - 112)
        print(f"call {call}: n={len(r)}  cam_pit-(x-112): median {np.median(d1):.1f} p5 {np.percentile(d1, 5):.1f} p95 {np.percentile(d1, 95):.1f}"
              f" | cam_pit-(cummax-112): median {np.median(d2):.1f} p5 {np.percentile(d2, 5):.1f} p95 {np.percentile(d2, 95):.1f}")
