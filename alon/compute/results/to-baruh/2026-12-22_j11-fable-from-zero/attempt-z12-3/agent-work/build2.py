"""Step 2 network: jump length is controlled.  A is pressed on the ground by a trigger (family A, B) and is
kept held while rising only as long as a reason to stay up exists (family R).
    python work/build2.py work/try2.npz
"""
import json
import sys

sys.path.insert(0, "work")
from netlib import Net, Expr, ROWS, COLS  # noqa: E402

K = 128.0          # weight of a "must hold" condition; larger than any evidence sum
MCOLS = range(0, 12)   # columns where Mario's feet can be (0..10 seen in the trace)


def add_rising(n):
    """conv1: RA, RB = feet of the newest frame at this cell AND Mario was lower shortly before (rising).
       conv3: group PR = RA + RB at exact cells."""
    n.new_c1("RA")      # frame 2 one row lower (column within +-1)
    n.c1_tap("RA", 3, 3, 0, 0, 1.0)
    n.c1_tap("RA", 3, 3, 1, 0, -1.0)
    for dc in (-1, 0, 1):
        n.c1_tap("RA", 2, 3, 1, dc, 1.0)
    n.w["1.bias"][n.c1["RA"]] = -1.0
    n.new_c1("RB")      # frame 2 in the same row, frame 1 one row lower
    n.c1_tap("RB", 3, 3, 0, 0, 1.0)
    n.c1_tap("RB", 3, 3, 1, 0, -1.0)
    for dc in (-1, 0, 1):
        n.c1_tap("RB", 2, 3, 0, dc, 1.0)
        n.c1_tap("RB", 1, 3, 1, dc, 1.0)
        n.c1_tap("RB", 2, 3, 1, dc, -1.0)
    n.w["1.bias"][n.c1["RB"]] = -2.0
    first = n.new_c3("PR", 4)
    for a in range(2):
        for b in range(2):
            for src in ("RA", "RB"):
                n.w["3.weight"][first + 2 * a + b, n.c1[src], a + 1, b + 1] = 1.0


def build():
    n = Net()
    add_rising(n)

    def stable(r):
        """3 conditions (each 0/1): frame 2 feet in row r, frames 1 and 0 feet at or above row r."""
        return n.feet_in_row(2, r) + n.feet_row_le(1, r) + n.feet_row_le(0, r)

    def no_ground(c):
        return (1.0 - n.cell("S3", 11, c)) if 0 <= c < COLS else Expr()

    # ---- family A: Mario stands at (r, c): take off --------------------------------------------
    for r in range(0, 11):
        for c in MCOLS:
            must = n.cell("P3", r, c) + n.cell("S3", r + 1, c) + stable(r)          # 5 conditions
            ev = Expr()
            for k in (1, 2, 3):
                ev = ev + n.cell("S3", r, c + k)              # wall / step ahead in Mario's row
            for k in (1, 2, 3, 4):
                ev = ev + n.cell("E3", r, c + k)              # enemy ahead in Mario's row
            for j in (1, 2, 3, 4):
                for k in range(1, 7):
                    ev = ev + n.cell("E3", r + j, c + k)      # enemy ahead on lower ground (Mario on a ledge)
            ev = ev + no_ground(c + 1)                        # pit starts in the next column
            n.add_unit(K * (must - 5.0) + ev, {4: 1.0}, {"fam": "A", "r": r, "c": c})

    # ---- family B: last chance at the edge of a pit (centre already over the pit) ---------------
    for r in range(0, 11):
        for c in MCOLS:
            if c == 0:
                continue
            must = n.cell("P3", r, c) + n.cell("S3", r + 1, c - 1) + stable(r)      # 5 conditions
            neg = n.cell("S3", r + 1, c) + (n.cell("S3", 11, c) if r + 1 != 11 else Expr())
            n.add_unit(K * (must - 5.0) - K * neg + 1.0, {4: 1.0}, {"fam": "B", "r": r, "c": c})

    # ---- family R: rising with feet at (r, c): keep A held while there is a reason ---------------
    for r in range(0, 10):
        for c in MCOLS:
            ev = Expr()
            for k in (1, 2, 3):
                ev = ev + n.cell("S3", r, c + k)              # obstacle still at feet level ahead
            ev = ev + n.cell("S3", r + 1, c + 1)              # or its top is right next to the feet
            ev = ev + no_ground(c + 1)                        # pit ahead / below-ahead
            for rr in range(r, ROWS):
                for k in (3, 4, 5, 6, 7):
                    ev = ev + n.cell("E3", rr, c + k)         # enemy where a release now would land
            n.add_unit(K * (n.cell("PR", r, c) - 1.0) + ev, {4: 1.0}, {"fam": "R", "r": r, "c": c})

    n.w["8.bias"][3] = 0.5      # default action: right + B
    return n


if __name__ == "__main__":
    net = build()
    net.save(sys.argv[1])
    json.dump(net.units, open(sys.argv[1].replace(".npz", "_units.json"), "w"))
    print("conv1 channels", len(net.c1), "conv3 channels", sum(k for _, k in net.c3.values()),
          "hidden units", len(net.units))
