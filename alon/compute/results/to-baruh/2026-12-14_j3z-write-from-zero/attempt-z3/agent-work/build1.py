"""Step 1: a reactive policy made of detectors that are tied to Mario's own cell (so they work wherever he is).

Action 1 (right + A)  <=>  NOT falling  AND  ( rising  OR  [standing AND (wall ahead OR enemy ahead OR drop ahead)] )

conv1 detectors (frame 3 = newest map). "feet" = Mario's cell whose cell below is not Mario (big Mario = 2 cells).
  R    at the feet cell: Mario was one row lower in frame 0, 1 or 2 (he rose within the last 3 decisions),
       and no solid cell right above him (after a head bump holding A is useless).          value 0..3
  F    one cell above the feet: in frame 2 Mario was 1 or 2 rows higher (he fell during the last decision). 0..2
  G    one cell below the feet: solid (diagnostic only).
  T1   one cell right of the feet, feet stand on solid: solid at 1 or 2 cells ahead in Mario's row.   0..2
  T2   same place and gate: enemy 1 or 2 cells ahead, in Mario's row, the row above or the row below. 0..5
  T3   below-right of the feet, feet stand on solid: the cell below-ahead and the one under it are not solid
       (a pit or a drop of 2 or more).                                                     0..1
conv3: one channel per detector that just adds it up over the map (kernel [.5,1,.5] x [.5,1,.5]).
hidden unit "jump" = ReLU(R + T1 + T2 + T3 - 10 F);  Q1 = jump, Q0 = 0.5.
The other hidden units copy single detectors (output weight 0) so that the trace shows what fired.
"""
import sys

import numpy as np

from netlib import EMP, ENE, MAR, SOL, Net

net = Net()
NEW = 3  # newest frame

# R: rising. centre = feet cell.
taps = [(NEW, MAR, 0, 0, 3.0), (NEW, MAR, 1, 0, -3.0), (NEW, SOL, -1, 0, -3.0)]
taps += [(f, MAR, 1, dj, 1.0) for f in (0, 1, 2) for dj in (-1, 0, 1)]
net.conv1("R", taps, -3.0)

# F: falling. centre = the cell above the feet.
# gate weight 2 = the largest sum the frame-2 taps can reach without the gate (big Mario: 2 cells).
taps = [(NEW, MAR, 1, 0, 2.0)]
taps += [(2, MAR, di, dj, 1.0) for di in (-1, 0) for dj in (-1, 0, 1)]
taps += [(2, MAR, 1, dj, -1.0) for dj in (-1, 0, 1)]
net.conv1("F", taps, -2.0)

# G: standing-looking (solid under the feet). centre = the cell below the feet.
net.conv1("G", [(NEW, MAR, -1, 0, 1.0), (NEW, SOL, 0, 0, 1.0)], -1.0)

# T1: wall ahead. centre = the cell right of the feet; gate = Mario at the left + solid under him.
A = 2.0
net.conv1("T1", [(NEW, MAR, 0, -1, A), (NEW, SOL, 1, -1, A), (NEW, SOL, 0, 0, 1.0), (NEW, SOL, 0, 1, 1.0)], -2 * A)

# T2: enemy ahead (1 or 2 columns, rows -1..+1). same centre and gate.
A = 6.0
taps = [(NEW, MAR, 0, -1, A), (NEW, SOL, 1, -1, A)]
taps += [(NEW, ENE, di, dj, 1.0) for di in (-1, 0, 1) for dj in (0, 1)]
net.conv1("T2", taps, -2 * A)

# T3: drop ahead. centre = below-right of the feet.
net.conv1("T3", [(NEW, MAR, -1, -1, 1.0), (NEW, SOL, 0, -1, 1.0), (NEW, SOL, 0, 0, -1.0), (NEW, SOL, 1, 0, -1.0)],
          -1.0)

for name in ("R", "F", "G", "T1", "T2", "T3"):
    net.conv3_sum("s" + name, {name: 1.0})

net.hidden("jump", [("sR", 1.0), ("sT1", 1.0), ("sT2", 1.0), ("sT3", 1.0), ("sF", -10.0)])
for name in ("R", "F", "G", "T1", "T2", "T3"):  # diagnostics, no output weight
    net.hidden("d" + name, [("s" + name, 1.0)])
net.out("jump", q1=1.0)
net.w["8.bias"][0] = 0.5

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "work/try1.npz"
    w = net.save(out)
    print("saved", out, {k: int((v != 0).sum()) for k, v in w.items()})
