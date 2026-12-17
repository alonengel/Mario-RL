"""Per-decision state table for one scoring call.

Usage (from <packet>):  python work/analysis/state/make_state.py CALL [--quiet]
Writes work/analysis/state/state_CALL.npz (one row per trace row, same order as log/calls/CALL/trace.npz).
Column meanings and reliability: work/analysis/state/README.md. Offline only: reads the trace, never plays.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(HERE))
from util import load_call  # noqa: E402
from camlib import Panorama, R0, SKY, prev_index, relative_scroll  # noqa: E402
from detect import detect, predicted_col  # noqa: E402

A_ACTIONS = np.array([2, 4, 5, 7, 9])
R_ACTIONS = np.array([1, 2, 3, 4])
L_ACTIONS = np.array([6, 7, 8, 9])
B_ACTIONS = np.array([3, 4, 8, 9])
HOLDS_A = np.isin(np.arange(12), A_ACTIONS)
HOLDS_R = np.isin(np.arange(12), R_ACTIONS)
HOLDS_L = np.isin(np.arange(12), L_ACTIONS)
HOLDS_B = np.isin(np.arange(12), B_ACTIONS)
END_CODE = {"died": 0, "time_limit": 1, "flag": 2}


def log(*a):
    if "--quiet" not in sys.argv:
        print(*a, flush=True)


def next_index(prev):
    nxt = np.full(len(prev), -1, dtype=np.int64)
    has = prev >= 0
    nxt[prev[has]] = np.flatnonzero(has)
    return nxt


def cameras(ep, st, xb, pic, prev, excl):
    """camera x (screen-left level x, screen px) per row, plus the background panorama and diagnostics.
    excl = (lo, hi): level-x window around Mario that is never used for the background."""
    s, conf, best = relative_scroll(pic, prev)
    crel = np.zeros(len(ep), np.int64)
    eps = np.unique(ep)
    for e in eps:
        m = np.flatnonzero(ep == e)
        crel[m] = np.cumsum(s[m])
    first = {e: np.flatnonzero(ep == e)[0] for e in eps}
    assumed0 = [e for e in eps if xb[first[e]] <= 80]
    if len(assumed0) < 3:
        assumed0 = list(eps)
    anchors = {e: 0 for e in eps}
    pano = None
    for rnd in range(2):
        cam = crel + np.array([anchors[e] for e in ep])
        use = np.isin(ep, assumed0) if rnd == 0 else np.ones(len(ep), bool)
        rows = np.flatnonzero(use)
        key = ep[rows] * 10**9 + cam[rows] * 10**4 + xb[rows]
        _, u = np.unique(key, return_index=True)
        pano = Panorama(int(cam.max() + 400)).build(pic, cam, excl, rows[np.sort(u)])
        new = {}
        for e in eps:
            m = np.flatnonzero(ep == e)[:6]
            x0 = int(xb[m[0]])
            cands = np.arange(0, max(x0, 0) + 1)
            errs = [np.mean([pano.match_error(pic[i], c + crel[i]) for i in m]) for c in cands]
            new[e] = int(cands[int(np.argmin(errs))])
        changed = [e for e in eps if new[e] != anchors[e]]
        anchors = new
        log(f"  camera round {rnd}: anchors != 0: { {int(e): anchors[e] for e in eps if anchors[e]} } changed {len(changed)}")
    cam = crel + np.array([anchors[e] for e in ep])
    # final panorama with the final cameras
    key = ep * 10**9 + cam * 10**4 + xb
    _, u = np.unique(key, return_index=True)
    pano = Panorama(int(cam.max() + 400)).build(pic, cam, excl, np.sort(u))
    # per-frame check: is cam the best integer camera within +-2 against the panorama?
    cam_ok = np.ones(len(ep), bool)
    cam_err = np.zeros(len(ep), np.float32)
    for i in range(len(ep)):
        errs = [pano.match_error(pic[i], cam[i] + o) for o in (-2, -1, 0, 1, 2)]
        cam_err[i] = errs[2]
        cam_ok[i] = int(np.argmin(errs)) == 2
    return cam, pano, dict(scroll=s, scroll_conf=conf, cam_err=cam_err, cam_ok=cam_ok)


def main(call):
    t0 = time.time()
    res, tr = load_call(call)
    ep, st, xb = tr["episode"], tr["step"], tr["x_before"].astype(np.int64)
    pic, q, act, rnd = tr["picture"], tr["q"].astype(np.float32), tr["action"].astype(np.int64), tr["random"]
    n = len(ep)
    prev = prev_index(ep, st)
    nxt = next_index(prev)
    hasp, hasn = prev >= 0, nxt >= 0
    pidx, nidx = np.maximum(prev, 0), np.maximum(nxt, 0)
    out = {"episode": ep, "step": st, "x_before": xb}

    # ---- movement -------------------------------------------------------------------------------
    x_after = np.where(hasn, xb[nidx], -1)
    out["x_after"] = x_after
    out["dx"] = np.where(hasn, (x_after - xb).astype(np.float32), np.nan).astype(np.float32)
    dx_prev = np.where(hasp, (xb - xb[pidx]).astype(np.float32), np.nan).astype(np.float32)
    out["dx_prev"] = dx_prev
    xmax = np.zeros(n, np.int64)
    since = np.zeros(n, np.int64)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        cm = np.maximum.accumulate(xb[m])
        xmax[m] = cm
        last = 0
        for k in range(len(m)):
            if k == 0 or xb[m[k]] > cm[k - 1]:
                last = k
            since[m[k]] = k - last
    out["x_max_so_far"] = xmax
    out["since_progress"] = since

    # ---- actions --------------------------------------------------------------------------------
    out["action"] = act
    out["random"] = rnd.astype(bool)
    prev_action = np.where(hasp, act[pidx], -1)
    out["prev_action"] = prev_action
    out["holds_A"] = HOLDS_A[act]
    out["holds_R"] = HOLDS_R[act]
    out["holds_L"] = HOLDS_L[act]
    out["holds_B"] = HOLDS_B[act]
    out["a_held_prev"] = np.where(hasp, HOLDS_A[act[pidx]].astype(np.int8), -1).astype(np.int8)
    a_run = np.full(n, -1, np.int64)   # decisions in a row that held A just before this one (-1 unknown)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        r = 0
        for k in range(1, len(m)):
            r = r + 1 if HOLDS_A[act[m[k - 1]]] else 0
            a_run[m[k]] = r
    out["a_run"] = a_run

    # ---- Q values -------------------------------------------------------------------------------
    order = np.argsort(-q, axis=1, kind="stable")
    qs = np.take_along_axis(q, order, 1)
    out["qmax"] = qs[:, 0]
    out["qgap"] = qs[:, 0] - qs[:, 1]
    greedy = np.argmax(q, 1)
    out["greedy"] = greedy
    out["greedy_holds_A"] = HOLDS_A[greedy]
    qc = q[np.arange(n), act]
    out["q_chosen"] = qc
    qa = np.where(HOLDS_A[None, :], q, -np.inf)
    qn = np.where(~HOLDS_A[None, :], q, -np.inf)
    out["qA_best"] = qa.max(1)
    out["qN_best"] = qn.max(1)
    out["a_pref"] = out["qA_best"] - out["qN_best"]           # > 0: greedy choice holds A
    qa_o = qa.copy()
    qa_o[np.arange(n), act] = -np.inf
    qn_o = qn.copy()
    qn_o[np.arange(n), act] = -np.inf
    out["margin_A"] = (qc - qa_o.max(1)).astype(np.float32)
    out["margin_nonA"] = (qc - qn_o.max(1)).astype(np.float32)
    out["stuck_q"] = out["qmax"] < 5
    log(f"  basic columns {time.time()-t0:.1f}s")

    # ---- camera ---------------------------------------------------------------------------------
    xp = np.where(hasp, xb[pidx], xb)          # the picture shows Mario ~1 frame late: cover both x values
    excl = (np.minimum(xb, xp) - 10, np.maximum(xb, xp) + 26)
    cam, pano, cdiag = cameras(ep, st, xb, pic, prev, excl)
    out["camera_x"] = cam
    out["scroll"] = cdiag["scroll"]
    out["cam_ok"] = cdiag["cam_ok"]
    out["cam_err"] = cdiag["cam_err"]
    sx = xb - cam
    out["mario_screen_x"] = sx
    out["at_left_edge"] = sx <= 8
    log(f"  cameras {time.time()-t0:.1f}s; cam_ok {cdiag['cam_ok'].mean():.4f}")

    # ---- Mario in the picture -------------------------------------------------------------------
    v = np.where(hasp, (xb - xb[pidx]) / 4.0, 0.0)
    jc = predicted_col(sx, v)
    out["mario_col_pred"] = jc.astype(np.float32)
    found = np.zeros(n, bool)
    top = np.full(n, -1, np.int64)
    bottom = np.full(n, -1, np.int64)
    col = np.full(n, np.nan, np.float32)
    mass = np.zeros(n, np.float32)
    dark = np.zeros(n, np.float32)
    extreme = np.zeros(n, np.float32)
    nruns = np.zeros(n, np.int64)
    extended = np.zeros(n, np.int8)
    exact_band = np.zeros(n, np.float32)
    gap_below = np.full(n, 99, np.int64)
    bg_behind = np.zeros(n, np.float32)
    bgs = {}
    for i in range(n):
        c = int(cam[i])
        if i > 0 and ep[i] != ep[i - 1]:
            bgs.clear()
        if c not in bgs:
            bgs[c] = pano.background(c)
        bg, exact, unst = bgs[c]
        pb = bottom[prev[i]] if hasp[i] and found[prev[i]] else None
        d = detect(pic[i, R0:].astype(np.float64), bg, exact, unst, jc[i], sx[i], pb)
        found[i], top[i], bottom[i], col[i], mass[i], nruns[i] = (
            d["found"], d["top"], d["bottom"], d["col"], d["mass"], d["nruns"])
        dark[i], extreme[i], extended[i] = d["dark"], d["extreme"], d["extended"]
        j0, j1 = max(int(round(jc[i])) - 2, 0), min(int(round(jc[i])) + 3, 84)
        if j1 > j0:
            exact_band[i] = exact[:, j0:j1].mean()
        if d["found"]:
            # static background under the feet, central columns: first row (1..6 below) that is not sky
            jj0, jj1 = max(int(round(col[i])) - 1, 0), min(int(round(col[i])) + 2, 84)
            rb, rt = bottom[i] - R0, top[i] - R0
            for k in range(1, 7):
                if rb + k < bg.shape[0] and (np.abs(bg[rb + k, jj0:jj1] - SKY) > 8).mean() >= 0.5:
                    gap_below[i] = k
                    break
            bg_behind[i] = (np.abs(bg[rt:rb + 1, jj0:jj1] - SKY) > 8).mean()
    out["found"] = found
    out["mario_row_top"] = top
    out["mario_row_bottom"] = bottom
    out["mario_col"] = col
    out["mario_mass"] = mass
    out["mario_dark"] = dark
    out["mario_extreme"] = extreme
    out["mario_nruns"] = nruns
    out["mario_extended"] = extended
    out["exact_bg"] = exact_band
    out["bg_behind"] = bg_behind
    out["gap_below"] = gap_below
    solid_below = found & (gap_below <= 2)
    out["solid_below"] = solid_below
    height = bottom - top + 1
    out["mario_reliable"] = (found & (np.abs(col - jc) <= 1.5) & (exact_band >= 1) & (extended == 0)
                             & (height >= 4) & (height <= 8) & ((bg_behind <= 0.5) | (mass >= 150)))
    log(f"  detection {time.time()-t0:.1f}s; found {found.mean():.4f}")

    # ---- vertical state -------------------------------------------------------------------------
    okp = hasp & found & found[pidx]
    dy = np.where(okp, (bottom - bottom[pidx]).astype(np.float32), np.nan).astype(np.float32)
    out["dy"] = dy
    dy_prev = np.where(hasp, dy[pidx], np.nan).astype(np.float32)
    dy_next = np.where(hasn, dy[nidx], np.nan).astype(np.float32)
    stand = np.isin(bottom, STAND_SET)
    out["at_stand_row"] = stand & found
    still = np.abs(np.nan_to_num(dy, nan=99)) <= 1
    falling = np.nan_to_num(dy, nan=-99) >= 2
    apex = (np.nan_to_num(dy_prev, nan=0) < -1) & still     # was rising, now flat: top of a jump
    on_ground = found & stand & solid_below & still & ~apex
    # landing: falling into this picture, feet at (or, because the picture lags one frame, up to 2 rows above) a
    # standing row with something under it, and NOT still falling in the next picture (uses the next row)
    near_stand = stand | np.isin(bottom + 1, STAND_SET) | np.isin(bottom + 2, STAND_SET)
    landing = found & falling & near_stand & (gap_below <= 4) & (np.nan_to_num(dy_next, nan=0) <= 1)
    out["landing"] = landing
    on_ground = on_ground | landing
    out["on_ground"] = on_ground
    airborne = found & ~on_ground
    out["airborne"] = airborne
    out["ascending"] = airborne & (np.nan_to_num(dy, nan=0) <= -1)
    out["descending"] = airborne & (np.nan_to_num(dy, nan=0) >= 1)
    out["can_jump"] = on_ground & (out["a_held_prev"] == 0)
    out["jump_start"] = out["can_jump"] & out["holds_A"]
    out["blocked"] = hasp & HOLDS_R[np.maximum(prev_action, 0)] & (prev_action >= 0) & (np.nan_to_num(dx_prev, nan=1) <= 0)

    # ---- episode bookkeeping --------------------------------------------------------------------
    ends = {r["episode"]: END_CODE.get(r["end"], -1) for r in res["episodes"]}
    lens = {r["episode"]: r["length"] for r in res["episodes"]}
    out["ep_end"] = np.array([ends[e] for e in ep], np.int8)
    out["steps_to_end"] = np.array([lens[e] for e in ep]) - st
    out["ep_max_x"] = np.array([{r["episode"]: r["max_x"] for r in res["episodes"]}[e] for e in ep])

    path = HERE / f"state_{call:03d}.npz"
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in out.items()})
    log(f"wrote {path} ({n} rows, {len(out)} columns) in {time.time()-t0:.1f}s")
    summary = {k: (float(np.nanmean(np.asarray(v, dtype=np.float64))) if np.asarray(v).dtype != object else None)
               for k, v in out.items()}
    (HERE / f"state_{call:03d}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return out


# Mario can only stand on tile tops (screen y = 16k). Feet row observed on call 0 for still frames: ground (y 208)
# -> 72 (mostly), 73 or 71; pipe 1 (176) -> 61; pipe 2 (160) -> 56/55; pipes 3-4 (144) -> 50/49.
# Rule: rows r with y/SY - 2 < r <= y/SY + 0.5 (SY = 240/84) for every tile top y.
STAND_SET = np.unique(np.concatenate([[r for r in range(84) if y / (240 / 84) - 2 < r <= y / (240 / 84) + 0.5]
                                      for y in range(32, 209, 16)]))


if __name__ == "__main__":
    main(int(sys.argv[1]))
