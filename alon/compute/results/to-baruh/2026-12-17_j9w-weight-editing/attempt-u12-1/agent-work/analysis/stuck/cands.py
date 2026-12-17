"""Hand-designed candidate edits (each returns a new weights dict built from base.npz; float32 kept).
Each candidate is a function f(w) -> w (modifies a copy). Deltas are chosen by reasoning, see report.md."""
import numpy as np

RA, RB, RAB, R = 2, 3, 4, 1


def c_349_ra(w, d=0.12):
    """Unit 349 (stuck/blocked detector) stops preferring 'back off left': its R+A weight is raised by d."""
    w["9.weight"][RA, 349] += np.float32(d)
    return w


def c_367_ra(w, d=0.20):
    """Unit 367 (pipe-base / stuck detector, silent in normal play) raises R+A by d per unit of activation."""
    w["9.weight"][RA, 367] += np.float32(d)
    return w


def c_right(w, d349=0.10, d367=0.10):
    """Direction-only: the stuck units 349 and 367 add the same d to all four right actions (R, R+A, R+B, R+A+B),
    so the network's own A/B choice among right actions is kept and only 'left/neutral vs right' changes."""
    for a in (R, RA, RB, RAB):
        w["9.weight"][a, 349] += np.float32(d349)
        w["9.weight"][a, 367] += np.float32(d367)
    return w


def c_unit_ra(w, u, d):
    """Generic: stuck unit u raises R+A by d per unit of activation."""
    w["9.weight"][RA, u] += np.float32(d)
    return w


def c_unit_acts(w, u, acts, d):
    """Stuck unit u raises each action in `acts` by d (e.g. R+A and 'up': presses go right, the network's own
    'up' releases keep their place relative to R+A)."""
    for a in acts:
        w["9.weight"][a, u] += np.float32(d)
    return w


def c_left_pen(w, u, p):
    """Stuck unit u stops voting for 'back off left': the four left actions (L, L+A, L+B, L+A+B) lose p per unit."""
    for a in (6, 7, 8, 9):
        w["9.weight"][a, u] -= np.float32(p)
    return w


def c_367_rarb(w, d_ra=0.20, d_rb=0.20):
    """Unit 367 votes for 'go right' with both R+A (keep holding / press A) and R+B (release A):
    redirects left/neutral choices to the right while leaving the A-vs-release choice to RA-vs-RB."""
    w["9.weight"][RA, 367] += np.float32(d_ra)
    w["9.weight"][RB, 367] += np.float32(d_rb)
    return w


CANDS = {
    "349ra12": lambda w: c_349_ra(w, 0.12),
    "367ra20": lambda w: c_367_ra(w, 0.20),
    "right10": lambda w: c_right(w, 0.10, 0.10),
    "367rarb20": lambda w: c_367_rarb(w, 0.20, 0.20),
    "367rarb20_30": lambda w: c_367_rarb(w, 0.20, 0.30),
    "379ra10": lambda w: c_unit_ra(w, 379, 0.10),
    "379ra08": lambda w: c_unit_ra(w, 379, 0.08),
    "379ra10_367left15": lambda w: c_left_pen(c_unit_ra(w, 379, 0.10), 367, 0.15),
    "367left15": lambda w: c_left_pen(w, 367, 0.15),
    "367raup20": lambda w: c_unit_acts(w, 367, (RA, 11), 0.20),
    "379raup10": lambda w: c_unit_acts(w, 379, (RA, 11), 0.10),
}
