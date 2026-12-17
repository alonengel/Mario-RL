"""Per-decision dump of one game (or all games) in the pipe zone, calls 0-5: Mario state (state table), recorded action,
the recorded network's Q (top 2, gap, a_pref), the step-4 network's greedy action and a_pref on the same observation
(from cache4), and the gap-2-3 Goomba (left edge, relative to Mario's x, direction).
Usage: python work/analysis/gap23b/gb04_dump.py CALL EP [XLO XHI]     (EP = all -> every game, written to dumps_CALL.txt)"""
import sys
import numpy as np
from gblib import load, HERE, ROOT, SHORT, HA, HL, vstate, cache, apref

GAP23 = ROOT / "work" / "analysis" / "gap23"


def goomba(call):
    f = (HERE if call >= 4 else GAP23) / f"goomba_{call:03d}.npz"
    return dict(np.load(f))


def dump_game(call, e, xlo, xhi, res, tr, z, g, c4, rowpos):
    out = [f"call {call} ep {e}: {res['episodes'][e]}"]
    m = np.flatnonzero(tr["episode"] == e)
    xb_all = tr["x_before"][m]
    sel = m[(xb_all >= xlo) & (xb_all <= xhi)]
    if len(sel) == 0:
        return out + ["  (no rows in the window)"]
    for i in range(sel[0], sel[-1] + 1):
        q = tr["q"][i]
        od = np.argsort(-q)
        xb = tr["x_before"][i]
        k = rowpos.get(i, -1)
        if k >= 0:
            q4 = c4["q"][k]
            g4 = int(q4.argmax())
            s4 = f"S4 {SHORT[g4]:3s} aP4{apref(q4)[0]:+6.2f}"
        else:
            s4 = "S4 ---              "
        gl = g["lx"][i]
        gs = f"G{gl:5.0f}({gl - xb:+4.0f}){'>' if g['dir'][i] > 0 else ('<' if g['dir'][i] < 0 else '?')}" if np.isfinite(gl) else "G   -          "
        dx = z["dx"][i]
        out.append(f"s{tr['step'][i]:4d} x{xb:5d} dx{dx:+5.1f} {SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} "
                   f"ft{z['mario_row_bottom'][i]:3d}{vstate(z, i)}{'J' if z['can_jump'][i] else ' '} ar{z['a_run'][i]:2d} "
                   f"aP{z['a_pref'][i]:+6.2f} {SHORT[od[0]]}/{SHORT[od[1]]} gap{q[od[0]]-q[od[1]]:5.2f} | {s4} | {gs}")
    return out


if __name__ == "__main__":
    call = int(sys.argv[1])
    which = sys.argv[2]
    xlo = int(sys.argv[3]) if len(sys.argv) > 3 else 480
    xhi = int(sys.argv[4]) if len(sys.argv) > 4 else 760
    res, tr, z = load(call)
    g = goomba(call)
    c4 = cache(call)
    rowpos = {int(r): k for k, r in enumerate(c4["rows"])}
    if which == "all":
        lines = []
        for e in range(30):
            lines += dump_game(call, e, xlo, xhi, res, tr, z, g, c4, rowpos) + [""]
        (HERE / f"dumps_{call:03d}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote dumps_{call:03d}.txt ({len(lines)} lines)")
    else:
        for e in which.split(","):
            print("\n".join(dump_game(call, int(e), xlo, xhi, res, tr, z, g, c4, rowpos)))
            print()
