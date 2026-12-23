"""Builds the hand-designed network.

Layer 1 (256 units): for each of the 32 code numbers c_i, eight units relu(c_i - j) and relu(-c_i - j), j = 0..3.
    From these, c_i = P0 - N0 exactly, and |c_i|^2 ~ (P0+N0) + 2(P1+N1) + 2(P2+N2) + 2(P3+N3) (piecewise linear).
Layer 2: one unit per scene landmark k:  relu(R_k^2 - |c - g_k|^2), where g_k is the measured mean code of the
    scene at camera position S_k.  It is > 0 only when the current code is within R_k of that scene's code.
    Last unit: a pseudo-random "release" unit for scenery that has no landmark yet.
Layer 3 (output): Q[4] (right+A+B) = sum of landmark units labelled "A"; Q[3] (right+B) = sum of those labelled "n".
"""
import numpy as np
SQ_BIAS = 5.36   # mean of (piecewise-linear |c|^2 - true |c|^2), measured on recorded codes

def layer1(w):
    for i in range(32):
        for j in range(4):
            w["1.weight"][8 * i + j, i] = 1.0;  w["1.bias"][8 * i + j] = -float(j)
            w["1.weight"][8 * i + 4 + j, i] = -1.0; w["1.bias"][8 * i + 4 + j] = -float(j)

def ball_unit(w, k, g, R2):
    g = np.asarray(g, np.float64)
    for i in range(32):
        w["3.weight"][k, 8 * i + 0] = 2 * g[i] - 1
        w["3.weight"][k, 8 * i + 4] = -2 * g[i] - 1
        for j in (1, 2, 3):
            w["3.weight"][k, 8 * i + j] = -2.0
            w["3.weight"][k, 8 * i + 4 + j] = -2.0
    w["3.bias"][k] = R2 + SQ_BIAS - float((g * g).sum())

def dither_unit(w, k, dims, tau):
    for i in dims:
        for j, s in zip(range(4), (1.0, -2.0, 2.0, -2.0)):
            w["3.weight"][k, 8 * i + j] = s
            w["3.weight"][k, 8 * i + 4 + j] = s
    w["3.bias"][k] = -tau

def build(landmarks, dither=None, b4=0.05, base="base.npz"):
    """landmarks: list of dicts with g (32,), R2, act (output index), gain."""
    w = dict(np.load(base))
    w = {k: v.copy() for k, v in w.items()}
    layer1(w)
    assert len(landmarks) <= 255
    for k, lm in enumerate(landmarks):
        ball_unit(w, k, lm["g"], lm["R2"])
        w["5.weight"][lm["act"], k] = lm["gain"]
    if dither is not None:
        dither_unit(w, 255, dither["dims"], dither["tau"])
        w["5.weight"][3, 255] = dither["gain"]
        w["5.bias"][4] = b4
    for k in w: w[k] = w[k].astype(np.float32)
    return w

def mlp(w, code):
    """numpy copy of the three editable layers, for checking a design on recorded codes."""
    h1 = np.maximum(code @ w["1.weight"].T + w["1.bias"], 0)
    h2 = np.maximum(h1 @ w["3.weight"].T + w["3.bias"], 0)
    return h2 @ w["5.weight"].T + w["5.bias"], h2
