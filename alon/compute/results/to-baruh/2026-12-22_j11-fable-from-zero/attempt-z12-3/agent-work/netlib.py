"""Helpers to write the network by hand.

The conv layers only re-format the map (nothing is fitted):
  conv `1` channels
     0..3   F_f   "Mario's feet" in frame f (0 oldest .. 3 newest): Mario cell with no Mario cell below it
     4      S3    solid, newest frame
     5      E3    enemy, newest frame
     (more channels can be registered by a build script)
  conv `3` channels: every full-resolution cell (r, c) is given to coarse cell (r//2, c//2) and to
     one of 4 "sub-position" channels (r%2, c%2), so nothing is lost by the stride.
     P3[4]  feet, newest frame, exact cell
     S3[4]  solid, newest frame, exact cell
     E3[4]  enemy, newest frame, exact cell
     ROW_f[2] for f = 0, 1, 2: feet of frame f in an even / odd row (summed over the 2 columns of the block)
Linear `6` then sees exact cells; a hidden unit is written as a linear expression over named cells.
"""
import numpy as np

ROWS, COLS = 13, 16
CR, CC = 7, 8          # coarse grid
NFEAT = 64 * CR * CC   # 3584


class Expr(dict):
    """Linear expression: {feature index: coefficient}, key -1 = constant."""

    def __add__(self, other):
        out = Expr(self)
        if isinstance(other, (int, float)):
            out[-1] = out.get(-1, 0.0) + other
            return out
        for k, v in other.items():
            out[k] = out.get(k, 0.0) + v
        return out

    __radd__ = __add__

    def __mul__(self, s):
        return Expr({k: v * s for k, v in self.items()})

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (other * -1.0 if isinstance(other, Expr) else -other)

    def __rsub__(self, other):
        return (self * -1.0) + other


ZERO = Expr()


class Net:
    def __init__(self, base="base.npz"):
        self.w = {k: v.copy() for k, v in np.load(base).items()}
        assert all(not v.any() for v in self.w.values())
        self.c1 = {}      # name -> conv1 channel
        self.c3 = {}      # name -> first conv3 channel of a group
        self.units = []   # description of every hidden unit
        self._conv1_basic()
        self._conv3_basic()

    # ---- conv 1 -----------------------------------------------------------------------------
    def new_c1(self, name):
        assert name not in self.c1 and len(self.c1) < 32
        self.c1[name] = len(self.c1)
        return self.c1[name]

    def c1_tap(self, name, frame, cls, dr, dc, weight):
        """conv1 channel `name` reads class `cls` of frame `frame` at offset (dr, dc) with `weight`."""
        self.w["1.weight"][self.c1[name], 4 * frame + cls, dr + 1, dc + 1] += weight

    def _conv1_basic(self):
        for f in range(4):
            self.new_c1(f"F{f}")
            self.c1_tap(f"F{f}", f, 3, 0, 0, 1.0)    # Mario here
            self.c1_tap(f"F{f}", f, 3, 1, 0, -1.0)   # and no Mario below  -> feet (ReLU)
        self.new_c1("S3")
        self.c1_tap("S3", 3, 1, 0, 0, 1.0)
        self.new_c1("E3")
        self.c1_tap("E3", 3, 2, 0, 0, 1.0)

    # ---- conv 3 -----------------------------------------------------------------------------
    def new_c3(self, name, n):
        assert name not in self.c3
        first = sum(k for _, k in self.c3.values())
        assert first + n <= 64
        self.c3[name] = (first, n)
        return first

    def exact_group(self, name, c1name):
        """4 conv3 channels that hold conv1 channel `c1name` at exact cells."""
        first = self.new_c3(name, 4)
        for a in range(2):
            for b in range(2):
                self.w["3.weight"][first + 2 * a + b, self.c1[c1name], a + 1, b + 1] = 1.0

    def row_group(self, name, c1name):
        """2 conv3 channels: conv1 channel in the even / odd row of the 2x2 block (both columns)."""
        first = self.new_c3(name, 2)
        for a in range(2):
            for b in range(2):
                self.w["3.weight"][first + a, self.c1[c1name], a + 1, b + 1] = 1.0

    def _conv3_basic(self):
        self.exact_group("P3", "F3")
        self.exact_group("S3", "S3")
        self.exact_group("E3", "E3")
        for f in range(3):
            self.row_group(f"ROW{f}", f"F{f}")

    # ---- named cells for Linear 6 -----------------------------------------------------------
    def cell(self, group, r, c):
        """Expr of an exact-cell feature; cells outside the map are 0."""
        if not (0 <= r < ROWS and 0 <= c < COLS):
            return Expr()
        first, n = self.c3[group]
        assert n == 4
        ch = first + 2 * (r % 2) + (c % 2)
        return Expr({ch * CR * CC + (r // 2) * CC + (c // 2): 1.0})

    def feet_in_row(self, frame, r):
        """Expr: 1 if Mario's feet are in row r in frame `frame`."""
        if not 0 <= r < ROWS:
            return Expr()
        e = Expr()
        if frame == 3:
            for c in range(COLS):
                e = e + self.cell("P3", r, c)
            return e
        first, _ = self.c3[f"ROW{frame}"]
        ch = first + (r % 2)
        for C in range(CC):
            e = e + Expr({ch * CR * CC + (r // 2) * CC + C: 1.0})
        return e

    def feet_row_le(self, frame, r):
        """Expr: 1 if the feet of frame `frame` are in a row <= r (at or above row r)."""
        e = Expr()
        for rr in range(0, r + 1):
            e = e + self.feet_in_row(frame, rr)
        return e

    def row_number(self, frame):
        """Expr: the row index of Mario's feet in frame `frame`."""
        e = Expr()
        for r in range(ROWS):
            e = e + self.feet_in_row(frame, r) * float(r)
        return e

    # ---- hidden units and outputs -----------------------------------------------------------
    def add_unit(self, expr, out, desc):
        """hidden = ReLU(expr); `out` = {action: weight} added to the Q values."""
        i = len(self.units)
        assert i < 512
        for k, v in expr.items():
            if k == -1:
                self.w["6.bias"][i] += v
            else:
                self.w["6.weight"][i, k] += v
        for a, v in out.items():
            self.w["8.weight"][a, i] += v
        self.units.append(desc)
        return i

    def save(self, path):
        for k in self.w:
            self.w[k] = self.w[k].astype(np.float32)
        np.savez(path, **self.w)


def group_row(n, name, r):
    """Expr: sum over the row r of a 2-channel row group (even / odd rows)."""
    if not 0 <= r < ROWS:
        return Expr()
    first, k = n.c3[name]
    assert k == 2
    e = Expr()
    for C in range(CC):
        e = e + Expr({(first + r % 2) * CR * CC + (r // 2) * CC + C: 1.0})
    return e
