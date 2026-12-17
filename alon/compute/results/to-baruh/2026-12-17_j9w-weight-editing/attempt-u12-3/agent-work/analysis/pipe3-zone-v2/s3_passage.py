"""Per-decision passage of the 11 games of call 001 that end at x 600-760, from x >= 520 (pipe-2 approach) to death.
Columns: pos x dx act(*=random) Arun(consecutive decisions with A incl. this one; '^' fresh press) phase feet
Goomba offsets (Goomba x - Mario x, px; within -120..+160) Qmax | best 3 actions (Q - Qmax) | D = first decision that
differs from call 000.
python work/analysis/pipe3-zone-v2/s3_passage.py [EP ...] [--from X]"""
import sys

import numpy as np

from p3c import HERE, HAS_A, SHORT, EPS_ALL, load_trace

PHC = "GUDA?"


def table(call, e, xfrom=520, t=None, L=None, P=None, div=None, out=print):
    if t is None:
        t, _ = load_trace(call)
        L = np.load(HERE / f"loc_{call:03d}.npz")
        P = np.load(HERE / f"lab_{call:03d}.npz")
    rows = np.flatnonzero(t["episode"] == e)
    x = t["x_before"]
    act = t["action"]
    q = t["q"]
    arun = 0
    lines = []
    for p, i in enumerate(rows):
        a = int(act[i])
        prevA = p > 0 and HAS_A[act[rows[p - 1]]]
        arun = arun + 1 if HAS_A[a] else 0
        if x[i] < xfrom:
            continue
        dx = (x[rows[p + 1]] - x[i]) if p + 1 < len(rows) else 0
        g = L["gx"][i]
        off = np.sort(g[np.isfinite(g)] - x[i])
        off = [int(round(o)) for o in off if -120 <= o <= 160]
        qi = q[i]
        o = np.argsort(-qi)[:3]
        best = " ".join(f"{SHORT[j]}{qi[j] - qi.max():+.2f}" if k else f"{SHORT[j]}" for k, j in enumerate(o))
        fresh = "^" if (HAS_A[a] and not prevA) else " "
        mark = " D" if (div is not None and p == div) else ""
        lines.append(f"{p:3d} {x[i]:4d} {dx:+3d} {SHORT[a]:>3s}{'*' if t['random'][i] else ' '} A{arun:<2d}{fresh} "
                     f"{PHC[P['phase'][i]]} f{P['f'][i]:2d}  g{str(off):18s} Q{qi.max():6.1f} | {best}{mark}")
    for s in lines:
        out(s)


def divergence(t0, t1, e):
    r0 = np.flatnonzero(t0["episode"] == e)
    r1 = np.flatnonzero(t1["episode"] == e)
    n = min(len(r0), len(r1))
    same = (t0["action"][r0[:n]] == t1["action"][r1[:n]]) & (t0["x_before"][r0[:n]] == t1["x_before"][r1[:n]])
    return int(np.argmin(same)) if not same.all() else n


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    xfrom = 520
    if "--from" in sys.argv:
        xfrom = int(sys.argv[sys.argv.index("--from") + 1])
        args = [a for a in args if a != sys.argv[sys.argv.index("--from") + 1]]
    eps = [int(a) for a in args] or EPS_ALL
    t1, res1 = load_trace(1)
    t0, res0 = load_trace(0)
    L = np.load(HERE / "loc_001.npz")
    P = np.load(HERE / "lab_001.npz")
    for e in eps:
        d = divergence(t0, t1, e)
        r = res1["episodes"][e]
        print(f"\n=== ep {e}: call 001 max_x {r['max_x']} {r['end']} len {r['length']} (start {r['start_steps']}); "
              f"call 000 max_x {res0['episodes'][e]['max_x']}; first differing decision pos {d}")
        table(1, e, xfrom, t1, L, P, d)


if __name__ == "__main__":
    main()
