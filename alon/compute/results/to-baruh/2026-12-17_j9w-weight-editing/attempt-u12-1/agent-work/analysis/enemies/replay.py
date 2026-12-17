"""Offline replay of hand-designed candidate edits on the recorded observations of call 0 (exact forward()).
Counts how many recorded greedy decisions change, split by context (near enemies, G1 zone, vertical state,
stuck plateau) and by type (A -> no A, no A -> A), and checks a list of pivotal decisions found in the death analysis.
Only reports counts; nothing is optimised.
Usage: python work/analysis/enemies/replay.py EDIT [EDIT ...]      (names in EDITS below)
       python work/analysis/enemies/replay.py --npz work/some_candidate.npz   (any edited network, e.g. from the lead)"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, valid_rows, obs_for, qh, NAMES  # noqa: E402
from enemylib import load_objs, ground_enemies  # noqa: E402

A_ACT = [2, 4, 5, 7, 9]
PAIR = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}     # A action -> same buttons without A


def e_bias_A(w, d=0.5):
    w["9.bias"][A_ACT] -= d
    return w


def e_u89_A(w, d=0.3):
    w["9.weight"][A_ACT, 89] -= d
    return w


def e_u227_RA(w):
    # remove unit 227's extra push of R+A relative to R+B / R (set its R+A weight to the mean of R and R+B)
    W = w["9.weight"]
    W[2, 227] = 0.5 * (W[1, 227] + W[3, 227])
    return w


def e_u432_noL(w):
    # unit 432 ('on the ground with an obstacle/enemy ahead'): give the Left actions the weights of the Right ones
    W = w["9.weight"]
    for l_, r_ in ((6, 1), (7, 2), (8, 3), (9, 4)):
        W[l_, 432] = W[r_, 432]
    return w


EDITS = {"bias_A_0.5": lambda w: e_bias_A(w, 0.5), "bias_A_1.0": lambda w: e_bias_A(w, 1.0),
         "u89_A_0.3": lambda w: e_u89_A(w, 0.3), "u89_A_0.15": lambda w: e_u89_A(w, 0.15),
         "u227_RA": e_u227_RA, "u432_noL": e_u432_noL}

# pivotal decisions from the death analysis: (episode, step, what the edit should do)
PIVOTS = [(0, 42, "noA"), (0, 43, "noA"), (8, 38, "noA"), (8, 39, "noA"), (27, 38, "noA"), (27, 39, "noA"),
          (11, 34, "noA"), (16, 45, "noA"), (0, 44, "noA"), (8, 41, "noA"), (27, 41, "noA"), (11, 35, "noA"),
          (16, 46, "noA"), (6, 187, "noA"), (18, 130, "noA"), (2, 410, "noA"), (26, 217, "noA"),
          (13, 75, "A"), (1, 78, "A"), (23, 81, "A"), (14, 69, "A")]


def main(names):
    res, tr = load_call(0)
    z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
    o, by_row = load_objs()
    rows = valid_rows(tr)
    obs = obs_for(tr, rows)
    w0 = base()
    q0 = tr["q"][rows].astype(np.float64)
    g0 = q0.argmax(1)
    HA = np.isin(np.arange(12), A_ACT)
    xb = tr["x_before"][rows]
    near = np.array([bool(ground_enemies(o, by_row, i, tr["x_before"][i], lo=-30, hi=100)) for i in rows])
    g1 = (xb >= 230) & (xb <= 310)
    stuck = q0.max(1) < 5
    asc, desc, gnd = z["ascending"][rows], z["descending"][rows], z["on_ground"][rows]
    jstart = z["jump_start"][rows]
    keyidx = {(int(tr["episode"][i]), int(tr["step"][i])): k for k, i in enumerate(rows)}
    for name in names:
        if name.endswith(".npz"):
            with np.load(name) as f:
                w = {k: f[k].copy() for k in f.files}
        else:
            w = {k: v.copy() for k, v in w0.items()}
            w = EDITS[name](w)
        q1, _ = qh(w, obs)
        g1_ = q1.argmax(1)
        ch = g1_ != g0
        a2n = HA[g0] & ~HA[g1_]
        n2a = ~HA[g0] & HA[g1_]
        print(f"\n=== {name}: changed {ch.sum()} of {len(rows)} ({ch.mean():.3f}); A->noA {a2n.sum()}, noA->A {n2a.sum()}")
        gA0 = HA[g0]
        air = z["airborne"][rows]
        for cname, m in (("G1 early hop starts x80-236", jstart & (xb >= 80) & (xb < 236) & ~stuck),
                         ("G1 early-hop air A x100-236", air & gA0 & (xb >= 100) & (xb < 236) & ~stuck),
                         ("G1 take-offs x236-262 (keep)", jstart & (xb >= 236) & (xb <= 262) & ~stuck),
                         ("G1 ascents x256-330 (keep)", asc & gA0 & (xb >= 256) & (xb <= 330) & ~stuck),
                         ("G1 descents A x234-270 (flip)", desc & gA0 & (xb >= 234) & (xb <= 270) & ~stuck),
                         ("near enemy (-30..100 px)", near & ~stuck), ("G1 zone x230-310", g1 & ~stuck),
                         ("ascending (non-stuck)", asc & ~stuck), ("descending (non-stuck)", desc & ~stuck),
                         ("on ground (non-stuck)", gnd & ~stuck), ("jump starts (recorded)", jstart & ~stuck),
                         ("stuck plateau qmax<5", stuck), ("all non-stuck", ~stuck)):
            print(f"  {cname:28s} n {m.sum():5d} changed {ch[m].mean():.3f} | A->noA {a2n[m].mean():.3f} noA->A {n2a[m].mean():.3f}")
        out = []
        for e, s, want in PIVOTS:
            k = keyidx.get((e, s))
            if k is None:
                continue
            ok = (not HA[g1_[k]]) if want == "noA" else HA[g1_[k]]
            out.append(f"{e}/{s}:{NAMES[g0[k]]}->{NAMES[g1_[k]]}{'(ok)' if ok else ''}")
        print("  pivots:", " ".join(out))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--npz"]
    main(args or list(EDITS))
