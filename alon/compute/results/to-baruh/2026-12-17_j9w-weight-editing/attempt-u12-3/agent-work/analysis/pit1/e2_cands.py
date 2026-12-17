"""Candidates evaluated offline (hand-specified, one size each; see REPORT.md for the reasoning):
 A  run-in release : W9[3,432] (R+B) += 0.20
 B  edge press     : W9[4,335] (R+A+B) += 0.40  +  brake without A: W9[7,432] (L+A) -= 0.10
 C  edge press alt : W9[4,370] (R+A+B) += 0.19  +  W9[7,432] (L+A) -= 0.10
python work/analysis/pit1/e2_cands.py A|B|C"""
import sys

from evalpit import evaluate

C = {
    "A": ({"w9": [(3, 432, 0.20)]}, "A run-in release u432->R+B +0.20"),
    "B": ({"w9": [(4, 335, 0.40), (7, 432, -0.10)]}, "B edge press u335->R+A+B +0.40, u432 L+A -0.10"),
    "C": ({"w9": [(4, 370, 0.19), (7, 432, -0.10)]}, "C edge press u370->R+A+B +0.19, u432 L+A -0.10"),
}
edit, name = C[sys.argv[1]]
evaluate(edit, name)
