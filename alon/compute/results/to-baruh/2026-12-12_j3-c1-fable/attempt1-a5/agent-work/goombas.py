"""Locate ground-level goombas in every picture (template match on rows 67..71) and cache
work/goomba_CALL.npz: col (N, 3) left columns of up to 3 goombas (-1 = none), sorted left to right."""
import sys
import numpy as np

T = np.array([[137, 137, 134, 128, 134, 137, 137],
              [137, 131, 114, 115, 114, 131, 137],
              [136, 121, 98, 86, 96, 120, 136],
              [134, 120, 142, 131, 142, 121, 133],
              [136, 130, 168, 198, 159, 112, 136]], dtype=np.float32) - 137.0


def locate(pics, thr=0.8):
    p = pics[:, 67:72, :].astype(np.float32) - 137.0  # (N, 5, 84)
    n = len(p)
    k = T.shape[1]
    tn = T / np.linalg.norm(T)
    score = np.zeros((n, 84 - k + 1), np.float32)
    for c in range(84 - k + 1):
        win = p[:, :, c:c + k]
        nrm = np.sqrt((win * win).sum((1, 2)))
        s = (win * tn).sum((1, 2)) / np.maximum(nrm, 1e-6)
        s[nrm < 60] = 0
        score[:, c] = s
    out = np.full((n, 3), -1)
    for i in range(n):
        s = score[i]
        cand = [c for c in range(len(s)) if s[c] > thr and s[c] == s[max(0, c - 3):c + 4].max()]
        for j, c in enumerate(cand[:3]):
            out[i, j] = c
    return out, score.max(1)


if __name__ == "__main__":
    call = sys.argv[1]
    t = np.load(f"log/calls/{call}/trace.npz")
    col, best = locate(t["picture"])
    np.savez(f"work/goomba_{call}.npz", col=col)
    has = (col >= 0).sum(1)
    print("frames with 0/1/2/3 goombas:", np.bincount(has, minlength=4))
    xb = t["x_before"]
    for x0 in range(0, 3200, 100):
        m = (xb >= x0) & (xb < x0 + 100)
        if m.any():
            print(f"x {x0:4d}: frames {m.sum():4d}, with goomba {(has[m] > 0).sum():4d}, best score median {np.median(best[m]):.2f}")
