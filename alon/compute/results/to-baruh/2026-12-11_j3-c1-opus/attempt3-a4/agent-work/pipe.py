"""Rough pipe locator (analysis only): leftmost column >= c0 where a tall bright band (>150 in >= 9 of rows 58-71)
starts. Bushes and clouds are too short / too high to qualify."""
import numpy as np
def pipe_left(pic, c0=40):
    p = pic.astype(np.int16)
    tall = (p[58:72, :] > 150).sum(0) >= 9
    cols = np.flatnonzero(tall)
    cols = cols[cols >= c0]
    return int(cols[0]) - 1 if cols.size else -1
