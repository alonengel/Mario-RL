"""Check that hidden units of network A equal those of network B: python same_units.py A.npz B.npz U1 [U2 ...]"""
import sys

import numpy as np

a, b = dict(np.load(sys.argv[1])), dict(np.load(sys.argv[2]))
for u in map(int, sys.argv[3:]):
    print(f"unit {u}: 7.weight row equal {np.array_equal(a['7.weight'][u], b['7.weight'][u])}, "
          f"7.bias equal {a['7.bias'][u] == b['7.bias'][u]}, 9.weight column equal {np.array_equal(a['9.weight'][:, u], b['9.weight'][:, u])}")
