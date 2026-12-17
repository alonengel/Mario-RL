"""Hand-designed candidate edits for the pits, all built on work/try1.npz (step-1 network) and using only the
reserved dead units 1, 2, 3. Each new unit is a thresholded copy of a trained unit:
    7.weight[k,:] = 7.weight[parent,:];  7.bias[k] = 7.bias[parent] - T   ->  h_k = relu(pre_parent - T)
and its 9.weight column is set to zero except the listed pushes.

P2OUT   unit 1 = relu(pre189 - 20), pushes R+B by +0.5 (pit-2 outer run-up: no hops, no A re-press, release)
P2OUTb  same with +1.0
EDGE    unit 2 = relu(pre37 - 16.5), pushes L, L+A, L+B, L+A+B by -1.0 (no left steering at pit edges)
P2BOTH  P2OUT + EDGE                       (recommended)
P2BOTHS P2OUTb + EDGE                      (stronger release)
P2RAB   negative control: unit 1 = relu(pre189 - 20) pushing R+A+B by +0.5 (the "hold A near pits" idea)
"""
import numpy as np

ACTION = {"noop": 0, "R": 1, "RA": 2, "RB": 3, "RAB": 4, "A": 5, "L": 6, "LA": 7, "LB": 8, "LAB": 9, "D": 10, "U": 11}
NOLEFT = {"L": -1.0, "LA": -1.0, "LB": -1.0, "LAB": -1.0}

# name: list of (dead unit k, parent unit, threshold T, {action: push})
CANDS = {
    "P2OUT": [(1, 189, 20.0, {"RB": 0.5})],
    "P2OUTb": [(1, 189, 20.0, {"RB": 1.0})],
    "EDGE": [(2, 37, 16.5, NOLEFT)],
    "P2BOTH": [(1, 189, 20.0, {"RB": 0.5}), (2, 37, 16.5, NOLEFT)],
    "P2BOTHS": [(1, 189, 20.0, {"RB": 1.0}), (2, 37, 16.5, NOLEFT)],
    "P2RAB": [(1, 189, 20.0, {"RAB": 0.5})],
}


def build(w_try1, spec):
    """Full weight dict (float32 copies) with the new units of spec applied on top of the step-1 network."""
    w = {k: v.copy() for k, v in w_try1.items()}
    for k, parent, T, push in spec:
        w["7.weight"][k, :] = w["7.weight"][parent, :]
        w["7.bias"][k] = w["7.bias"][parent] - np.float32(T)
        w["9.weight"][:, k] = 0.0
        for a, d in push.items():
            w["9.weight"][ACTION[a], k] = np.float32(d)
    for v in w.values():
        assert v.dtype == np.float32
    return w


def q_new(Q, pre, spec):
    """Exact replay from cached step-1 Q and pre-activations (dead units 1-3 contribute 0 in the step-1 network)."""
    Q = Q.astype(np.float64).copy()
    for k, parent, T, push in spec:
        h = np.maximum(pre[:, parent].astype(np.float64) - T, 0.0)
        for a, d in push.items():
            Q[:, ACTION[a]] += h * d
    return Q
