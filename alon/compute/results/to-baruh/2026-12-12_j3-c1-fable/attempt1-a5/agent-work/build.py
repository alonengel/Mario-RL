"""Hand-built edits.  Each function takes a weight dict and returns an edited copy."""
import numpy as np


def copy(w):
    return {k: v.copy() for k, v in w.items()}


def fi(ch, r, c):
    """index of conv feature (channel, grid row, grid col) among the 3136 inputs of Linear 7"""
    return ch * 49 + r * 7 + c


def set_unit(w, u, terms, bias, d9):
    """Replace hidden unit u by a hand-made detector.
    terms: {(ch, r, c): weight}; its output adds d9 * relu(sum + bias) to Q1 - Q0 (split evenly on both rows)."""
    w["7.weight"][u, :] = 0.0
    for (ch, r, c), v in terms.items():
        w["7.weight"][u, fi(ch, r, c)] = v
    w["7.bias"][u] = bias
    w["9.weight"][0, u] = -d9 / 2
    w["9.weight"][1, u] = d9 / 2
    return w


def wait_unit(w, u=None, g=4.0, k4=2.0, bias=0.0, chans=(40, 43, 4)):
    """'A pit is ahead but still far: do not jump yet.'
    Gap channels (40, 43, 4) in the bottom grid row fire when a gap in the ground is centred in their field.
    +1 on grid cols 5 and 6 (gap far ahead), -k4 on grid col 4 (gap close: let the network jump)."""
    w = copy(w)
    terms = {}
    for ch in chans:
        terms[(ch, 6, 5)] = 1.0
        terms[(ch, 6, 6)] = 1.0
        terms[(ch, 6, 4)] = -k4
    return set_unit(w, u, terms, bias, -g)
