"""Check that the reserved dead units (7, 8, 9) are never active in either call (recorded hidden and exact try1/base
forward), and print their current 7.weight row norm, 7.bias, 9.weight column and max pre-activation.
Usage: python p17_dead.py"""
import numpy as np
from pzc import load, HERE, ROOT, load_weights, features

w = load_weights(ROOT / "work" / "try1.npz")
for u in (7, 8, 9):
    print(f"unit {u}: |7.weight row| {np.linalg.norm(w['7.weight'][u]):.3f}, 7.bias {w['7.bias'][u]:+.4f}, 9.weight col max |.| {np.abs(w['9.weight'][:, u]).max():.4f}")
for call in (0, 1):
    res, tr, z = load(call)
    c = np.load(HERE / f"cache_{call:03d}.npz")
    print(f"call {call}: recorded hidden max for 7,8,9: {[float(tr['hidden'][:, u].max()) for u in (7, 8, 9)]};"
          f" try1 cache max: {[float(c['H_try1'][:, u].max()) for u in (7, 8, 9)]}")
