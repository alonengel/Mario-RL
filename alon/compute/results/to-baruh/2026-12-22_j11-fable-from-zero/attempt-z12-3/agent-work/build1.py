"""Step 1 network: run right (right+B), jump (right+A+B) by rule.  Run from the packet folder:
    python work/build1.py work/try1.npz
"""
import json
import sys

sys.path.insert(0, "work")
from netlib import Net, Expr, ROWS, COLS  # noqa: E402

K = 64.0   # weight of a "must hold" condition; larger than any evidence sum


def build():
    n = Net()

    def stable(r):
        """3 conditions (each 0/1): frame 2 feet in row r, frames 1 and 0 feet at or above row r."""
        return n.feet_in_row(2, r) + n.feet_row_le(1, r) + n.feet_row_le(0, r)

    # ---- family A: Mario stands at (r, c) and something ahead calls for a jump --------------------
    for r in range(0, 11):
        for c in range(COLS):
            must = n.cell("P3", r, c) + n.cell("S3", r + 1, c) + stable(r)          # 5 conditions
            near = Expr()
            for k in (1, 2, 3):
                near = near + n.cell("S3", r, c + k)          # wall / step ahead in Mario's row
                near = near + n.cell("E3", r, c + k)          # enemy ahead in Mario's row
                near = near + n.cell("E3", r + 1, c + k)      # enemy ahead one row lower
            if c + 1 < COLS:
                near = near + 1.0 - n.cell("S3", 11, c + 1)   # pit: no ground in the next column
            far = n.cell("E3", r, c + 4)                      # enemy 4 cells ahead ...
            ceil = n.cell("S3", r - 3, c + 1) + n.cell("S3", r - 3, c + 2)   # ... unless a low ceiling cuts the jump
            z = K * (must - 5.0) + 4.0 * near + far - ceil
            n.add_unit(z, {4: 1.0}, {"fam": "A", "r": r, "c": c})

    # ---- family B: last chance at the edge of a pit (centre already over the pit) ---------------
    for r in range(0, 11):
        for c in range(1, COLS):
            must = (n.cell("P3", r, c) + n.cell("S3", r + 1, c - 1) + stable(r))    # 5 conditions
            neg = n.cell("S3", r + 1, c) + (n.cell("S3", 11, c) if r + 1 != 11 else Expr())
            z = K * (must - 5.0) - K * neg + 1.0
            n.add_unit(z, {4: 1.0}, {"fam": "B", "r": r, "c": c})

    # ---- rising: hold A while the newest row change was upward -----------------------------------
    w = n.row_number(1) + 2.0 * n.row_number(2) - 3.0 * n.row_number(3)
    n.add_unit(w, {4: 2.0}, {"fam": "RISE"})

    n.w["8.bias"][3] = 0.5      # default action: right + B
    return n


if __name__ == "__main__":
    net = build()
    net.save(sys.argv[1])
    json.dump(net.units, open(sys.argv[1].replace(".npz", "_units.json"), "w"))
    print("conv1 channels", len(net.c1), "conv3 channels", sum(k for _, k in net.c3.values()),
          "hidden units", len(net.units))
