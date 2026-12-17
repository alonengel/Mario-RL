"""Every traversal of pipe 2 -> gap 2-3 -> pipe 3, per game, for one call. Automatic event extraction from the state
table and the Goomba track (g04), checked by hand against dumps_CALL.txt.

Columns:
  spawn  : first decision with camera >= 404 (the gap Goomba appears at the right screen edge then; t = step - spawn)
  route  : LJ   long running jump from the ground (take-off x < 586) that crosses pipe 2 without touching its top
           LJtop  long jump that lands on the pipe-2 top, then TOPjump / TOPwalk (jump from the top or walk off)
           BASE standing jump from the pipe-2 base (x >= 586 on the ground), then over/top...
  to     : take-off x (step) of the jump that crosses pipe 2 (ground take-off) and its A hold length
  air L  : Left actions in the air between that take-off and the gap landing (g = greedy, r = random) with x
  land   : first ground contact in the gap (x 641-735, feet row >= 66): x, t, dx of the previous decision, A held in
           the previous decision (A! = cannot jump), Goomba left edge relative to Mario and its direction (> right, < left)
  next   : first jump start after that landing (x, Goomba rel, hold) or 'none'
  out    : X3 = got past x 740 (pipe 3 crossed), else death x and place
Writes work/analysis/gap23/trav_CALL.txt and trav_CALL.npz (one record per game).
Usage: python work/analysis/gap23/g06_traversals.py CALL"""
import sys
import numpy as np
from g23lib import load, HERE, SHORT, HOLDS_A, HOLDS_L

call = int(sys.argv[1])
res, tr, z = load(call)
g = dict(np.load(HERE / f"goomba_{call:03d}.npz"))
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
ft, og, js, ahp, dxp = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool), z["a_held_prev"], z["dx_prev"]
cam = z["camera_x"]


def goomba_at(i, e):
    """Goomba left edge and direction at row i (nearest detection within +-1 row of the same game)."""
    for j in (i, i - 1, i + 1):
        if 0 <= j < len(ep) and ep[j] == e and np.isfinite(g["lx"][j]):
            d = g["dir"][j]
            if d == 0:  # look back a little for a direction
                for k in range(j - 1, max(j - 6, -1), -1):
                    if ep[k] == e and g["dir"][k] != 0:
                        d = g["dir"][k]
                        break
            return g["lx"][j], d, j - i
    return np.nan, 0, 0


def hold_len(i, mlast):
    n = 0
    k = i
    while k <= mlast and HOLDS_A[act[k]]:
        n += 1
        k += 1
    return n


lines, recs = [], []
for e in range(30):
    r = res["episodes"][e]
    m = np.flatnonzero(ep == e)
    mlast = m[-1]
    head = f"e{e:2d} max {r['max_x']:4d} {r['end']:5s}"
    sp = m[cam[m] >= 404]
    if len(sp) == 0 or xb[m].max() < 600:
        lines.append(head + "  (did not reach pipe 2)")
        recs.append(dict(ep=e, route="none"))
        continue
    i_sp = sp[0]
    s0 = st[i_sp]
    cross = m[xb[m] > 640]
    if len(cross) == 0:
        lines.append(head + f"  spawn s{s0}; never past x 640")
        recs.append(dict(ep=e, route="stuck_p2"))
        continue
    i_c = cross[0]
    # last ground contact before crossing
    before = m[(m < i_c) & og[m]]
    i_g = before[-1] if len(before) else -1
    top_contacts = m[(m < i_c) & og[m] & (ft[m] <= 58) & (xb[m] >= 596) & (xb[m] <= 640)]
    route = ""
    info = []
    # take-off of the jump that crosses (or reaches the top)
    if i_g >= 0 and ft[i_g] <= 58 and 596 <= xb[i_g] <= 640:
        # on the pipe-2 top before crossing
        first_top = top_contacts[0]
        # how did he get onto the top: the last ground (ft>=66) jump start before first_top
        js_g = m[(m < first_top) & js[m] & (ft[m] >= 66)]
        if len(js_g):
            k = js_g[-1]
            kind = "BASE" if xb[k] >= 586 else "LJ"
            route = f"{kind}->top"
            info.append(f"to x{xb[k]}(s{st[k]}) h{hold_len(k, mlast)}")
        else:
            route = "?->top"
        info.append(f"top x{xb[first_top]}(s{st[first_top]}) A{'!' if ahp[first_top] == 1 else '-'}")
        js_top = m[(m >= first_top) & (m < i_c + 1) & js[m] & (ft[m] <= 58)]
        if len(js_top):
            k = js_top[-1]
            route += ":TOPjump"
            info.append(f"topjump x{xb[k]}(s{st[k]}) h{hold_len(k, mlast)}")
            k_to = k
        else:
            route += ":TOPwalk"
            info.append(f"walkoff x{xb[i_g]}(s{st[i_g]})")
            k_to = i_g
    else:
        js_g = m[(m < i_c) & js[m] & (ft[m] >= 66)]
        if len(js_g):
            k = js_g[-1]
            route = "BASE:over" if xb[k] >= 586 else "LJ"
            info.append(f"to x{xb[k]}(s{st[k]}) dx{dxp[k]:.0f} h{hold_len(k, mlast)}")
            k_to = k
        else:
            route = "?"
            k_to = i_c
    # gap landing
    land = m[(m > i_c - 1) & og[m] & (xb[m] > 640) & (xb[m] <= 735) & (ft[m] >= 66)]
    rec = dict(ep=e, route=route, spawn=int(s0))
    if len(land):
        i_l = land[0]
        gl, gd, _ = goomba_at(i_l, e)
        lefts = [f"{'g' if not rnd[k] else 'r'}{SHORT[act[k]]}@{xb[k]}" for k in range(k_to, i_l) if HOLDS_L[act[k]]]
        apress = [f"{'g' if not rnd[k] else 'r'}{SHORT[act[k]]}@{xb[k]}/ft{ft[k]}" for k in range(max(k_to + 1, i_l - 3), i_l) if HOLDS_A[act[k]]]
        info.append("airL[" + " ".join(lefts) + "]")
        info.append(f"LAND x{xb[i_l]} t{st[i_l]-s0} dx{dxp[i_l]:.0f} A{'!' if ahp[i_l] == 1 else '-'} G{gl - xb[i_l]:+.0f}{'>' if gd > 0 else ('<' if gd < 0 else '?')}")
        if apress:
            info.append("lateA[" + " ".join(apress) + "]")
        rec.update(land_x=int(xb[i_l]), land_t=int(st[i_l] - s0), land_dx=float(dxp[i_l]), land_A=int(ahp[i_l] == 1),
                   g_rel=float(gl - xb[i_l]), g_dir=int(gd), n_left=len(lefts))
        nxt = m[(m >= i_l) & js[m] & (xb[m] <= 722)]
        if len(nxt):
            k = nxt[0]
            gl2, gd2, _ = goomba_at(k, e)
            info.append(f"next jump x{xb[k]}(+{st[k]-st[i_l]}) G{gl2 - xb[k]:+.0f}{'>' if gd2 > 0 else ('<' if gd2 < 0 else '?')} h{hold_len(k, mlast)}")
        else:
            info.append("next jump none")
    else:
        lefts = [f"{'g' if not rnd[k] else 'r'}{SHORT[act[k]]}@{xb[k]}" for k in range(k_to, min(i_c + 15, mlast + 1)) if HOLDS_L[act[k]] and not og[k]]
        info.append("airL[" + " ".join(lefts) + "]")
        info.append("no gap landing")
    crossed = (xb[m] >= 740).any()
    if crossed:
        out = "X3"
    else:
        mx = r["max_x"]
        out = f"died {mx} " + ("gap" if mx < 714 else "base")
    rec["out"] = out
    lines.append(head + f"  spawn s{s0}  {route:18s} " + " | ".join(info) + f"  => {out}")
    recs.append(rec)
txt = "\n".join(lines)
print(txt)
(HERE / f"trav_{call:03d}.txt").write_text(txt + "\n", encoding="utf-8")
np.save(HERE / f"trav_{call:03d}.npy", np.array(recs, dtype=object), allow_pickle=True)
