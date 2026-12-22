"""Building blocks for the hand edits (all sizes chosen by hand, see the why*.md files)."""
import numpy as np

A_ACTIONS = [2, 4, 5, 7, 9]          # actions that hold A
RISE_UNITS = {503: 0.9, 113: 0.9, 277: 0.9, 254: 0.6, 289: 0.6, 402: 0.45, 318: 0.45, 469: 0.225, 95: 0.225, 158: 0.225}


def base():
    return {k: v.copy() for k, v in np.load("base.npz").items()}


def fidx(ch, R, C):
    """index of conv3 feature (channel, row, col) in the flattened 3584 vector"""
    return ch * 56 + R * 8 + C


def free_units(w0):
    """hidden units that are untouched by training (tiny input weights, never active), in index order"""
    n = np.linalg.norm(w0["6.weight"], axis=1)
    return [int(u) for u in np.flatnonzero(n < 0.8)]


def add_rise_hold(w, scale=1.0):
    """step 1: units that fire while Mario moves up vote for R+A (2) and R+A+B (4)."""
    for u, k in RISE_UNITS.items():
        w["8.weight"][2, u] += np.float32(k * scale)
        w["8.weight"][4, u] += np.float32(k * scale)


def new_unit(w, u, feats, theta, out):
    """turn free hidden unit u into  ReLU(sum_i weight_i * conv3[feature_i] - theta)  and give it output weights `out` {action: weight}."""
    w["6.weight"][u, :] = 0.0
    for (ch, R, C), wt in feats.items():
        w["6.weight"][u, fidx(ch, R, C)] = np.float32(wt)
    w["6.bias"][u] = np.float32(-theta)
    w["8.weight"][:, u] = 0.0
    for a, wt in out.items():
        w["8.weight"][a, u] = np.float32(wt)


# trial T2 only: 'Mario (screen column 7) is coming down in the row above the ground, or has just touched down'
FALL7 = {(11, 5, 3): 1.0, (42, 5, 4): 1.0, (47, 5, 3): 1.0, (12, 4, 3): 1.0, (63, 3, 4): 1.0, (44, 6, 4): 1.0}


def add_fall_release(w, u, gain=8.0, theta=1.0):
    new_unit(w, u, FALL7, theta, {a: -gain for a in A_ACTIONS})


# step 2: the same idea with features that never respond to a motionless picture
LOW = {(11, 5, 3): 1.0, (42, 5, 4): 1.0}                      # coming down in the row above the ground / touching down (column 7)
HIGH = {(61, 2, 3): 1.0, (20, 2, 4): 1.0, (8, 2, 3): 1.0}     # coming down 3-5 rows above the ground (column 7): onto pipes, stairs


def add_release_units(w, u_low, u_high, g_low=8.0, g_high=4.0, theta=0.5):
    new_unit(w, u_low, LOW, theta, {a: -g_low for a in A_ACTIONS})
    new_unit(w, u_high, HIGH, theta, {a: -g_high for a in A_ACTIONS})


def add_action_bias(w, left=3.0, idle=2.0):
    """prefer the four right-moving actions: lower the bias of left actions (6-9) and of noop / A / down / up (0, 5, 10, 11)."""
    for a in (6, 7, 8, 9):
        w["8.bias"][a] -= np.float32(left)
    for a in (0, 5, 10, 11):
        w["8.bias"][a] -= np.float32(idle)


def save(w, path):
    b = base()
    for k in b:
        w[k] = w[k].astype(np.float32)
        assert w[k].shape == b[k].shape
    np.savez(path, **w)
    ch = {k: int((w[k] != b[k]).sum()) for k in b if (w[k] != b[k]).any()}
    print("saved", path, "changed:", ch)
