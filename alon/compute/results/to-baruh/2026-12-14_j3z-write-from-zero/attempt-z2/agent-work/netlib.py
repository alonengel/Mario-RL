"""Hand-designed network builder ("rule compiler") for the Mario grid network.

Nothing here is fitted or searched: every weight is written from a rule I chose.

Layout of the design
--------------------
conv 1 (32 ch, 3x3)  : local detectors on the one-hot maps, each a single ReLU of a few +-1 weights.
conv 3 (64 ch, s=2)  : pure "phase" copy.  A full-resolution map k is carried by 4 channels 4k+2a+b
                       (a = row parity, b = col parity); channel (a,b) uses only kernel entry [a+1, b+1],
                       so conv-3 cell (R, C) holds the conv-1 value at map cell (2R+a, 2C+b).
                       => Linear 6 sees up to 16 full-resolution maps, nothing is lost by the stride.
Linear 6 (512)       : "gated rule units".  Unit (rule, r, c) = ReLU( K*(gate[r,c] - 1) + sum_j w_j * map_j[r+dr_j, c+dc_j] )
                       gate is a 0/1 conv-1 detector that is 1 only at Mario's own cell, so the unit is
                       silent unless Mario is at (r, c); then it counts the reasons to press A, read at
                       offsets relative to Mario.
Linear 8             : Q[1] = sum(units * out_weight) - 0.5,  Q[0] = 0.   Press A  <=>  some rule unit >= 1.
"""
import numpy as np

ROWS, COLS = 13, 16
EMPTY, SOLID, ENEMY, MARIO = 0, 1, 2, 3
T0, T1, T2, T3 = 3, 2, 1, 0  # frame index of "now", "1 decision ago", ... in the stack (frame 3 = newest)


def ich(frame, cls):
    """input channel of (frame, class)"""
    return 4 * frame + cls


class Net:
    def __init__(self, base_path="base.npz"):
        with np.load(base_path) as z:
            self.w = {k: np.zeros_like(z[k]) for k in z.files}
        self.conv1_names = {}   # name -> conv1 channel
        self.maps = {}          # name -> map index k (FC-visible full-resolution map)
        self.units = []         # description of each Linear-6 unit
        self.K = 20.0

    # ---- conv 1 -------------------------------------------------------------------------------
    def conv1(self, name, terms, bias=0.0):
        """terms: list of (frame, cls, dr, dc, weight): reads input cell (y+dr, x+dc)."""
        ch = len(self.conv1_names)
        assert ch < 32, "out of conv1 channels"
        self.conv1_names[name] = ch
        for frame, cls, dr, dc, wt in terms:
            assert -1 <= dr <= 1 and -1 <= dc <= 1
            self.w["1.weight"][ch, ich(frame, cls), dr + 1, dc + 1] += wt
        self.w["1.bias"][ch] = bias
        return ch

    # ---- conv 3: carry a conv1 channel (or a sum of them) at full resolution ----------------------
    def carry(self, name, sources):
        """sources: list of (conv1 name, weight). The carried map is ReLU(sum) (all sums used are >= 0)."""
        k = len(self.maps)
        assert k < 16, "out of conv3 map slots"
        self.maps[name] = k
        for a in (0, 1):
            for b in (0, 1):
                for src, wt in sources:
                    self.w["3.weight"][4 * k + 2 * a + b, self.conv1_names[src], a + 1, b + 1] += wt
        return k

    def feat(self, name, y, x):
        """index in the 3584 flattened features of map `name` at cell (y, x); None if off the map."""
        if not (0 <= y < ROWS and 0 <= x < COLS):
            return None
        k = self.maps[name]
        ch = 4 * k + 2 * (y % 2) + (x % 2)
        return ch * 56 + (y // 2) * 8 + (x // 2)

    # ---- Linear 6 / 8: gated rule units ----------------------------------------------------------
    def rule(self, label, gate, r, c, terms, out_weight=1.0, bias=0.0):
        """unit = ReLU(K*(gate[r,c]-1) + bias + sum w*map[y,x]);  terms: list of (map name, y, x, weight) in
        absolute cells (cells off the map are skipped = read as 0)."""
        u = len(self.units)
        assert u < 512, "out of hidden units"
        g = self.feat(gate, r, c)
        assert g is not None
        self.w["6.weight"][u, g] += self.K
        self.w["6.bias"][u] = -self.K + bias
        for name, y, x, wt in terms:
            f = self.feat(name, y, x)
            if f is not None:
                self.w["6.weight"][u, f] += wt
        self.w["8.weight"][1, u] = out_weight
        self.units.append((label, r, c))
        return u

    def finish(self, out_bias=-0.5):
        self.w["8.bias"][1] = out_bias
        for k, v in self.w.items():
            assert v.dtype == np.float32 and np.isfinite(v).all(), k
        return self.w

    def save(self, path):
        np.savez(path, **self.finish())
        np.save(path.replace(".npz", "_units.npy"), np.array(self.units, dtype=object), allow_pickle=True)


def stacks_from_trace(trace_path):
    """Rebuild the (4,13,16) stacks from the pictures of a trace. Only rows whose 3 predecessors are the 3 previous
    decisions of the same episode are returned (the very first decisions of an episode are skipped)."""
    t = np.load(trace_path)
    ep, step, pic = t["episode"], t["step"], t["picture"]
    idx = [i for i in range(3, len(ep)) if ep[i - 3] == ep[i] and step[i - 3] == step[i] - 3]
    idx = np.array(idx)
    stacks = np.stack([pic[idx - 3], pic[idx - 2], pic[idx - 1], pic[idx]], axis=1)
    return idx, stacks, t
