"""Hand-made edits of the network. Every number here is chosen by hand (see the why*.md files).

A "new unit" reuses a hidden unit that never fires in the baseline games (its weights are still the
small random initial values): its row of 7.weight is cleared, a few weights are set by hand, and its
two output weights in 9.weight are set to +-k/2 so that it only moves Q1-Q0.
"""
import numpy as np


def feat(ch, row, col):
    return ch * 49 + row * 7 + col


def new_unit(w, h, inputs, bias, k):
    """hidden[h] = ReLU(sum(weight * conv feature) + bias);  Q1 - Q0 += k * hidden[h]."""
    w["7.weight"][h, :] = 0.0
    for f, v in inputs.items():
        w["7.weight"][h, f] = v
    w["7.bias"][h] = bias
    w["9.weight"][0, h] = -k / 2.0
    w["9.weight"][1, h] = +k / 2.0


def step1(w, kw=10.0, kg=8.0):
    """Pit controller built on channel 43, bottom row (fires only at the left edge of a pit)."""
    # WAIT: the left edge of a pit is 40..90 screen pixels ahead -> do not jump (and release A if in the air)
    new_unit(w, 59, {feat(43, 6, 6): 1.0, feat(43, 6, 5): 1.0}, 0.0, -kw)
    # GO: the edge is closer than about 40 pixels, or under Mario -> jump and keep A held
    new_unit(w, 76, {feat(43, 6, 4): 1.0, feat(43, 6, 3): 1.0, feat(19, 5, 6): 1.0}, -0.2, +kg)
    return w


def load(path="base.npz"):
    return {k: v.copy() for k, v in np.load(path).items()}


def save(w, path):
    for k in w:
        assert w[k].dtype == np.float32
    np.savez(path, **w)
