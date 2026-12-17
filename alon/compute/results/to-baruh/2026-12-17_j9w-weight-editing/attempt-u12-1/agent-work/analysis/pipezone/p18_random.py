"""Random (forced) actions of a game in a call between two steps: step, action, A-holding or not.
The random schedule (which decision indices are random, and the random action) is fixed per game and the same in
every call, as long as the game lasts that long.
Usage: python p18_random.py CALL EP FROM TO"""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A

call, e, lo, hi = (int(a) for a in sys.argv[1:5])
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & tr["random"] & (tr["step"] >= lo) & (tr["step"] <= hi))
print(f"call {call} ep {e} (length {res['episodes'][e]['length']}): random actions in steps {lo}..{hi}:")
print("  " + ", ".join(f"s{tr['step'][i]} {SHORT[tr['action'][i]]}{'' if HOLDS_A[tr['action'][i]] else ' (release)'}" for i in m))
