"""Locate pipes in every picture (left edge column of the pipe body just above the ground) and cache
work/pipe_CALL.npz: left (N, 3) columns of up to 3 pipes (-1 = none), sorted left to right.
Template = horizontal brightness profile of a pipe body (rows 64..70 average)."""
import sys
import numpy as np

PROFILE = np.array([116, 182, 166, 216, 185, 148, 120, 129, 175, 140, 128], dtype=np.float32) - 137.0


def locate(pics, thr=0.78):
    prof = pics[:, 67:72, :].astype(np.float32).mean(1) - 137.0  # (N, 84)
    n = len(prof)
    k = len(PROFILE)
    tn = PROFILE / np.linalg.norm(PROFILE)
    out = np.full((n, 3), -1)
    score = np.zeros((n, 84 - k + 1), np.float32)
    for c in range(84 - k + 1):
        win = prof[:, c:c + k]
        nrm = np.linalg.norm(win, axis=1)
        s = (win * tn).sum(1) / np.maximum(nrm, 1e-6)
        s[nrm < 60] = 0
        score[:, c] = s
    for i in range(n):
        s = score[i]
        cand = [c for c in range(len(s)) if s[c] > thr and s[c] == s[max(0, c - 3):c + 4].max()]
        for j, c in enumerate(cand[:3]):
            out[i, j] = c
    return out


if __name__ == "__main__":
    call = sys.argv[1]
    t = np.load(f"log/calls/{call}/trace.npz")
    left = locate(t["picture"])
    np.savez(f"work/pipe_{call}.npz", left=left)
    has = (left >= 0).sum(1)
    print("frames with 0/1/2/3 pipes:", np.bincount(has, minlength=4))
    xb = t["x_before"]
    for x0 in range(0, 3200, 200):
        m = (xb >= x0) & (xb < x0 + 200)
        if m.any():
            print(f"x {x0:4d}: frames {m.sum():4d}, with pipe {(has[m] > 0).sum():4d}")
