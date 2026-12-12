"""Helpers to build candidate networks and evaluate them on recorded (or synthetic) inputs."""
import numpy as np

GAP_CH = (4, 40, 43, 2)


def load_base():
    return dict(np.load("base.npz"))


def shift_gap(w, channels=GAP_CH, rows=(6,), amount=1.0):
    """Every hidden unit reads the gap channels from one grid column further LEFT than before:
    new W[u, ch, r, c] = old W[u, ch, r, c+1] (c = 0..5), new W[u, ch, r, 6] = 0.
    A gap that really is at grid column c is then treated like a gap at column c+1, i.e. 8 picture
    pixels (24 screen pixels) further to the right / further ahead of Mario.
    amount < 1 blends old and new."""
    w = {k: v.copy() for k, v in w.items()}
    W = w["7.weight"].reshape(512, 64, 7, 7)
    for ch in channels:
        for r in rows:
            old = W[:, ch, r, :].copy()
            new = np.zeros_like(old)
            new[:, :6] = old[:, 1:]
            W[:, ch, r, :] = ((1 - amount) * old + amount * new).astype(np.float32)
    w["7.weight"] = W.reshape(512, 3136).astype(np.float32)
    return w


def dq_of(w, feat):
    """feat (N, 3136) float32 -> (dq, hidden)"""
    h = np.maximum(feat @ w["7.weight"].T + w["7.bias"], 0)
    q = h @ w["9.weight"].T + w["9.bias"]
    return q[:, 1] - q[:, 0], h
