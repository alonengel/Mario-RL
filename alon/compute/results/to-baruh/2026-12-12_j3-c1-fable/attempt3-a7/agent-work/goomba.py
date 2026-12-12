import numpy as np
def goomba_cols(p):
    """centre columns of goombas standing at ground level (rows 67-72) in an 84x84 picture"""
    p = p.astype(int)
    out = []
    r69, r71, r68, r66 = p[69], p[71], p[68], p[65]
    c = 1
    while c < 82:
        if 78 <= r69[c] <= 106 and r71[c] >= 150 and r66[c] == 137 and 105 <= r68[c] <= 125:
            c0 = c
            while c < 82 and 78 <= r69[c] <= 112: c += 1
            out.append((c0 + c - 1) / 2.0)
        else:
            c += 1
    return out
