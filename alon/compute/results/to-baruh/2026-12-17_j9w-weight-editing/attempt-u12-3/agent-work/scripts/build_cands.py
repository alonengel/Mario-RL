"""Build candidate networks for step 1 (hand-specified variants). python build_cands.py NAME"""
import sys

import numpy as np

from common import ROOT
from edit_tools import base, check_and_save

F = np.float32


def e2(w):
    # Goomba-close-and-standing unit 122: release A by penalising R+A+B only (first-goomba analyst, mid-window value)
    w["9.weight"][4, 122] += F(-0.18)


def e1c_half(w):
    w["9.weight"][4, 349] += F(0.5257)
    w["9.weight"][4, 367] += F(0.3628)


def u367_only(w, d=0.9):
    w["9.weight"][4, 367] += F(d)


def step1(w):
    u367_only(w, 0.9)
    e2(w)


def go_right(w, u, c):
    # same bonus to R+B (3) and R+A+B (4): keeps the net's own A-release/press choice, removes left / in-place moves
    w["9.weight"][3, u] += F(c)
    w["9.weight"][4, u] += F(c)


def step2(w):
    step1(w)
    go_right(w, 349, 0.6)


def p1pit(w, c382=1.0, c432=0.15):
    w["9.weight"][4, 382] += F(c382)   # 'edge just ahead' unit: press R+A+B at the pit edge
    w["9.weight"][7, 432] += F(-c432)  # discourage L+A (braking while holding A) -> the brake becomes a release


def pair_shift(w, d):
    # prefer releasing A (R+B) over holding/pressing it (R+A+B) by d whenever the two are close
    w["9.bias"][4] += F(-d / 2)
    w["9.bias"][3] += F(d / 2)


def release_upcancel(w, d, k):
    # release bias d on the R+A+B/R+B pair, cancelled while rising by units that fire more when Mario rises
    pair_shift(w, d)
    for u in (448, 228, 273):
        w["9.weight"][4, u] += F(k / 2)
        w["9.weight"][3, u] += F(-k / 2)


SPECS = {
    "s3_rel15": lambda w: (step2(w), release_upcancel(w, 1.5, 1.5 / 17.5)),
    "s3_pair10": lambda w: (step2(w), pair_shift(w, 1.0)),
    "s3_p1pit": lambda w: (step2(w), p1pit(w)),
    "s2_right349_06": lambda w: (step1(w), go_right(w, 349, 0.6)),
    "s2_right349_10": lambda w: (step1(w), go_right(w, 349, 1.0)),
    "s2_right322_06": lambda w: (step1(w), go_right(w, 322, 0.6)),
    "v1_u367": lambda w: (u367_only(w, 0.9)),
    "v1_u367_e2": lambda w: (u367_only(w, 0.9), e2(w)),
    "v2_e1chalf_e2": lambda w: (e1c_half(w), e2(w)),
}

if __name__ == "__main__":
    name = sys.argv[1]
    w = base()
    SPECS[name](w)
    out = ROOT / "work" / "cands" / f"{name}.npz"
    out.parent.mkdir(exist_ok=True)
    check_and_save(w, out)
