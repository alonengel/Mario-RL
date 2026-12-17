"""Every traversal of pipe 2 -> gap 2-3 -> pipe 3, per game, for calls 0-5 (gap23/g06_traversals.py extended: Goomba
tables of gap23 for calls 0-3 and of gb03 for calls 4-5; plus the approach: the last ground contact before the
crossing jump, the pipe-1-top hop, the A state at the run-up landing, and the descent presses).

Columns (see gap23/g06): route LJ / LJ->top / BASE->top / BASE:over; to = take-off x (step), dx, A hold length;
airL = Left actions in the air (g greedy, r random); LAND = first gap ground contact (x 641-735, feet >= 66): x, t since
the Goomba trigger, dx, A held at the landing (A!), Goomba left edge relative to Mario (> walking right, < left);
DESC = A presses in the descent before LAND (decisions where A goes from released to pressed while airborne at
x 641-735, with feet row): "g"/"r" greedy/random; next = first jump after LAND; out = X3 (past x 740) or death.
Writes trav_CALL.txt and trav_CALL.npy (list of dicts).
Usage: python work/analysis/gap23b/gb05_traversals.py CALL [CALL ...]"""
import sys
import numpy as np
from gblib import load, HERE, ROOT, SHORT, HA, HL

GAP23 = ROOT / "work" / "analysis" / "gap23"


def goomba_table(call):
    return dict(np.load((HERE if call >= 4 else GAP23) / f"goomba_{call:03d}.npz"))


def run(call):
    res, tr, z = load(call)
    g = goomba_table(call)
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
    ft, og, js, ahp, dxp = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool), z["a_held_prev"], z["dx_prev"]
    cam = z["camera_x"]

    def goomba_at(i, e):
        for j in (i, i - 1, i + 1, i - 2, i + 2):
            if 0 <= j < len(ep) and ep[j] == e and np.isfinite(g["lx"][j]):
                d = g["dir"][j]
                if d == 0:
                    for k in range(j - 1, max(j - 6, -1), -1):
                        if ep[k] == e and g["dir"][k] != 0:
                            d = g["dir"][k]
                            break
                return g["lx"][j], d
        return np.nan, 0

    def hold_len(i, mlast):
        n = 0
        k = i
        while k <= mlast and HA[act[k]]:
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
        before = m[(m < i_c) & og[m]]
        i_g = before[-1] if len(before) else -1
        top_contacts = m[(m < i_c) & og[m] & (ft[m] <= 58) & (xb[m] >= 596) & (xb[m] <= 640)]
        route = ""
        info = []
        rec = dict(ep=e, spawn=int(s0))
        k_to = i_c
        if i_g >= 0 and ft[i_g] <= 58 and 596 <= xb[i_g] <= 640:
            first_top = top_contacts[0]
            js_g = m[(m < first_top) & js[m] & (ft[m] >= 66)]
            if len(js_g):
                k = js_g[-1]
                kind = "BASE" if xb[k] >= 586 else "LJ"
                route = f"{kind}->top"
                info.append(f"to x{xb[k]}(s{st[k]}) dx{dxp[k]:.0f} h{hold_len(k, mlast)}")
                rec.update(to_x=int(xb[k]), to_s=int(st[k]), to_dx=float(dxp[k]), to_hold=hold_len(k, mlast))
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
                rec.update(to_x=int(xb[k]), to_s=int(st[k]), to_dx=float(dxp[k]), to_hold=hold_len(k, mlast))
                k_to = k
            else:
                route = "?"
        # approach: run-up landing before the take-off (last touchdown at feet >= 66 with x 440-594 before k_to)
        if "to_s" in rec:
            kk = np.flatnonzero((ep == e) & (st == rec["to_s"]))[0]
            prevg = m[(m < kk) & og[m] & (xb[m] >= 380)]
            seg = []
            # contiguous ground run ending at the take-off
            j = kk
            while j - 1 >= m[0] and og[j - 1]:
                j -= 1
            rec["runup_land_x"] = int(xb[j])
            rec["runup_land_A"] = int(ahp[j] == 1)
            rec["runup_land_ft"] = int(ft[j])
            seg.append(f"runup from x{xb[j]}(s{st[j]}) ft{ft[j]} A{'!' if ahp[j] == 1 else '-'}")
            info.insert(0, " ".join(seg))
        rec["route"] = route
        land = m[(m > i_c - 1) & og[m] & (xb[m] > 640) & (xb[m] <= 735) & (ft[m] >= 66)]
        if len(land):
            i_l = land[0]
            gl, gd = goomba_at(i_l, e)
            lefts = [f"{'g' if not rnd[k] else 'r'}{SHORT[act[k]]}@{xb[k]}" for k in range(k_to, i_l) if HL[act[k]]]
            desc = []
            for k in range(k_to + 1, i_l):
                if HA[act[k]] and not HA[act[k - 1]] and not og[k] and xb[k] > 640:
                    desc.append(f"{'g' if not rnd[k] else 'r'}{SHORT[act[k]]}@{xb[k]}/ft{ft[k]}(-{i_l - k})")
            info.append("airL[" + " ".join(lefts) + "]")
            info.append(f"LAND x{xb[i_l]}(s{st[i_l]}) t{st[i_l]-s0} dx{dxp[i_l]:.0f} A{'!' if ahp[i_l] == 1 else '-'} "
                        f"G{gl - xb[i_l]:+.0f}{'>' if gd > 0 else ('<' if gd < 0 else '?')}")
            if desc:
                info.append("DESC[" + " ".join(desc) + "]")
            rec.update(land_x=int(xb[i_l]), land_s=int(st[i_l]), land_t=int(st[i_l] - s0), land_dx=float(dxp[i_l]),
                       land_A=int(ahp[i_l] == 1), g_rel=float(gl - xb[i_l]), g_dir=int(gd), n_left=len(lefts),
                       n_desc=len(desc))
            nxt = m[(m >= i_l) & js[m] & (xb[m] <= 722)]
            if len(nxt):
                k = nxt[0]
                gl2, gd2 = goomba_at(k, e)
                info.append(f"next jump x{xb[k]}(+{st[k]-st[i_l]}) G{gl2 - xb[k]:+.0f}{'>' if gd2 > 0 else ('<' if gd2 < 0 else '?')} h{hold_len(k, mlast)}")
            else:
                info.append("next jump none")
        else:
            lefts = [f"{'g' if not rnd[k] else 'r'}{SHORT[act[k]]}@{xb[k]}" for k in range(k_to, min(i_c + 15, mlast + 1)) if HL[act[k]] and not og[k]]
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
    (HERE / f"trav_{call:03d}.txt").write_text(txt + "\n", encoding="utf-8")
    np.save(HERE / f"trav_{call:03d}.npy", np.array(recs, dtype=object), allow_pickle=True)
    return txt


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(f"===== call {c}")
        print(run(int(c)))
