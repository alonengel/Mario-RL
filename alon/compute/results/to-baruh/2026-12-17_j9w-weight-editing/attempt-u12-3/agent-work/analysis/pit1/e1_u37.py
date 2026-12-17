"""Candidate P1 (pit edge): on the pit-ahead unit u37,
  W9[4,37] (R+A+B) += 0.23   -> the unit no longer blocks the press at the pit edge once A is released
  W9[7,37] (L+A)   -= 0.08   -> the first braking row brakes WITHOUT A (L / L+B), so it is a release
Sizes from the margin table p10_qrows.txt / p7_rows.txt: ep 18 x1096 needs RAB +2.60 at u37 13.8 (>0.188), ep 18 x1085
must stay L (3.62 at u37 13.1: <0.276); ep 16 x1093 needs >0.098, ep 8 x1091 >0.053. LA must drop below L/L+B at
ep 16 x1082 (0.37 at u37 13.0: >0.028) and ep 8 x1081 (0.07 at 13.3)."""
from evalpit import evaluate

evaluate({"w9": [(4, 37, 0.23), (7, 37, -0.08)]}, "P1 u37: R+A+B +0.23, L+A -0.08")
