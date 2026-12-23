"""Builds the hand-designed network: place cells along the level + an action table.

Layer 1 (256 = 32 code numbers x 8): for every code number x the pieces ReLU(x-k), ReLU(-x-k), k in {0, 0.5, 1, 2}.
        They give x itself (ReLU(x)-ReLU(-x)) and a broken-line version of x^2 (exact at 0, .5, 1, 2, 3).
Layer 2: one "place cell" per landmark: ReLU(1 - |code - template|^2 / R^2), template = the code the compression
        model gives at that camera position. Plus a few "stripe" units used only where no place is known.
Layer 5: every place cell votes for the action written for its place.
"""
import numpy as np

KNOTS = np.array([0.0, 0.5, 1.0, 2.0])
SLOPE = np.array([0.5, 1.0, 1.5, 2.0])  # x^2 ~ sum SLOPE[j] * ReLU(|x| - KNOTS[j])
A_RUN, A_JUMP = 3, 4                    # right+B, right+A+B


def qfun(x):
    ax = np.abs(x)
    return sum(SLOPE[j] * np.maximum(ax - KNOTS[j], 0) for j in range(4))


def layer1():
    W = np.zeros((256, 32), np.float32); b = np.zeros(256, np.float32)
    for i in range(32):
        for sg, off in ((1.0, 0), (-1.0, 4)):
            for j in range(4):
                W[i * 8 + off + j, i] = sg
                b[i * 8 + off + j] = -KNOTS[j]
    return W, b


def build(base, cells, stripes=(), stripe_eps=0.17, gain=10.0, bias_jump=0.3, bias_run=0.0, stripe_w=1.0):
    """cells: list of dicts {t: template(32), R: radius, votes: {action: weight}}"""
    w = {k: v.copy() for k, v in base.items()}
    w["1.weight"], w["1.bias"] = layer1()
    W3 = np.zeros((256, 256), np.float64); b3 = np.zeros(256, np.float64)
    W5 = np.zeros((12, 256), np.float64); b5 = np.full(12, -5.0)
    b5[A_JUMP], b5[A_RUN] = bias_jump, bias_run
    assert len(cells) + len(stripes) <= 256, (len(cells), len(stripes))
    for k, c in enumerate(cells):
        t = np.asarray(c["t"], np.float64); r2 = float(c["R"]) ** 2
        for i in range(32):
            W3[k, i * 8 + 0] = (-SLOPE[0] + 2 * t[i]) / r2
            W3[k, i * 8 + 4] = (-SLOPE[0] - 2 * t[i]) / r2
            for j in (1, 2, 3):
                W3[k, i * 8 + j] = -SLOPE[j] / r2
                W3[k, i * 8 + 4 + j] = -SLOPE[j] / r2
        b3[k] = 1.0 + (qfun(t).sum() - 2 * (t * t).sum()) / r2
        for a, wt in c["votes"].items():
            W5[a, k] = gain * wt
    for n, d in enumerate(stripes):
        k = len(cells) + n
        W3[k, d * 8 + 0] = -1.0 / stripe_eps
        W3[k, d * 8 + 4] = -1.0 / stripe_eps
        b3[k] = 1.0
        W5[A_RUN, k] = stripe_w
    w["3.weight"], w["3.bias"] = W3.astype(np.float32), b3.astype(np.float32)
    w["5.weight"], w["5.bias"] = W5.astype(np.float32), b5.astype(np.float32)
    return w


def run_code(w, code):
    """layers 1, 3, 5 on codes (same arithmetic as forward(), in numpy float32)"""
    h1 = np.maximum(code.astype(np.float32) @ w["1.weight"].T + w["1.bias"], 0)
    h2 = np.maximum(h1 @ w["3.weight"].T + w["3.bias"], 0)
    return h2 @ w["5.weight"].T + w["5.bias"], h2
