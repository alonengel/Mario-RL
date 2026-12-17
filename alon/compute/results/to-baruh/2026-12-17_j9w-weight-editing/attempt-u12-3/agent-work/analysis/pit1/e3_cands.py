"""Candidates D and A+D (hand-specified; sizes from p10_qrows.txt / p7_rows.txt):
 D   edge press   : W9[4,382] (R+A+B) += 1.00  (u382 'edge just ahead': removes most of its anti-R+A+B bias,
                    -1.330 -> -0.330; column mean -0.600)
     + brake without A: W9[7,432] (L+A) -= 0.15  (only rows where L+A was the argmax and u432 > 0 can change)
     window: ep 18 x1096 needs RAB +2.60 at u382 2.9 (>0.90); ep 16 x1093 1.31 at 2.3; ep 8 x1091 0.76 at 1.3;
     A-held rows that must stay L: ep 18 x1085 (3.62 at 0.6), ep 6 x1085 (u382 0).
     L+A must fall below L / L+B at ep 16 x1082 (0.37 at u432 4.5 -> >0.082) and ep 8 x1081 (0.07 at 7.3).
 AD  = A (W9[3,432] += 0.20) + D
python work/analysis/pit1/e3_cands.py D|AD"""
import sys

from evalpit import evaluate

C = {
    "D": ({"w9": [(4, 382, 1.00), (7, 432, -0.15)]}, "D edge press u382->R+A+B +1.00, u432 L+A -0.15"),
    "AD": ({"w9": [(3, 432, 0.20), (4, 382, 1.00), (7, 432, -0.15)]}, "A+D"),
}
edit, name = C[sys.argv[1]]
evaluate(edit, name)
