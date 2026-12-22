"""Hand edits, each a small function on the weight dict (float32 kept). No fitting: every number is chosen by hand."""
import numpy as np
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]      # units that are on while Mario advances at his normal column (sum ~300)
ASC = [318,277,402,158,254,289,95,503,469,189,286,386,263,113]  # units that fire while Mario rises
A_ACT = [2,4,5,7,9]; LEFT = [6,7,8,9]; NONA = [0,1,3,6,8,10,11]
BB_REF = 300.0                                                   # typical sum of the BB units in the normal regime

def cp(w): return {k: v.copy() for k, v in w.items()}

def gate(W8, actions, amount):
    """Add `amount` to Q[actions] in the normal regime only: spread over the BB units, zero when they are silent."""
    for a in actions:
        W8[a, BB] += np.float32(amount / BB_REF)

def e1_silent_default(w, margin=0.3):
    """Silent regime (Mario not advancing, every unit off): R+A+B becomes the default action."""
    w = cp(w); W8, b8 = w["8.weight"], w["8.bias"]
    for h in (487, 204, 457):          # the only units still on in the silent regime; they favour left/idle actions
        W8[:, h] = W8[:, h].mean()     # keep their value, remove their action preference
    b8[4] += np.float32(margin)        # R+A+B wins when no unit speaks
    gate(W8, [4], -margin)             # ...and the bonus is cancelled when the network is active
    return w

def e2_no_A_unless_rising(w, eps=2.0, kappa=0.04):
    """Normal regime: pressing A costs eps, except while rising (ASC units give it back)."""
    w = cp(w); W8 = w["8.weight"]
    gate(W8, A_ACT, -eps)
    for a in A_ACT:
        W8[a, ASC] += np.float32(kappa)
    return w

def e3_no_left(w, delta=2.0):
    """Normal regime: left actions cost delta."""
    w = cp(w); W8 = w["8.weight"]
    gate(W8, LEFT, -delta)
    return w
