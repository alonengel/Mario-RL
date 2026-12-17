"""Shared loader for the landing-detector analysis (call 000; offline statistics only, no game play, no fitting).

All per-row arrays returned by load() are aligned with the 13053 rebuilt rows (R = feat_000 rows = hidden_exact rows).
Definitions (phase labels from work/analysis/jump-phase/labels.npz: 0 GROUND 1 UP 2 DOWN 3 APEX 4 UNSURE):
  LAND  = DOWN row whose next picture is GROUND (the last decision before touchdown)
  FG    = first GROUND row after a DOWN row (newest picture on the support, older pictures higher)
  gk    = length of the current GROUND run up to and including this row (0 if not GROUND)
  uk    = index of this row inside its UP run (1 = first UP picture after leaving the support), 0 if not UP
  dk    = index inside a DOWN run, 0 if not DOWN
  lvl   = support level relevant to the row: GROUND -> own feet; LAND -> feet of the next (ground) picture;
          UP -> feet of the last GROUND picture before the run; DOWN -> feet at the end of the run's landing (if any)
  m     = Mario's screen x (screen px, 0..255; 0 = pushed against the left edge); picture column ~ m*84/256
  regime: LOW Qmax<=5, MID 5<Qmax<=50, HIGH Qmax>50 (recorded Q)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # never write .pyc files next to shared modules outside this folder
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
from common import NAMES, load_trace, load_weights, stack_index  # noqa: E402,F401

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
PAIRS = [(2, 1), (4, 3), (5, 0), (7, 6), (9, 8)]  # (A-action, twin)
TIMEOUT_EPS = (3, 4, 15, 24, 28)


def per_trace_labels(t, lab, loc):
    """Run indices and levels on the full trace (13143 rows)."""
    ep = t["episode"]
    ph = lab["phase"]
    f = loc["y"].astype(float)
    n = len(ep)
    same_prev = np.r_[False, ep[1:] == ep[:-1]]
    same_next = np.r_[ep[1:] == ep[:-1], False]
    gk = np.zeros(n, int)
    uk = np.zeros(n, int)
    dk = np.zeros(n, int)
    for k in range(n):
        p = ph[k]
        if p == 0:
            gk[k] = gk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 0 else 1
        elif p == 1:
            uk[k] = uk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 1 else 1
        elif p == 2:
            dk[k] = dk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 2 else 1
    land = lab["land"].astype(bool)
    fg = np.zeros(n, bool)
    fg[1:] = (ph[1:] == 0) & (ph[:-1] == 2) & same_prev[1:]
    # level
    lvl = np.full(n, np.nan)
    lvl[ph == 0] = f[ph == 0]
    nxt = np.flatnonzero(land)
    lvl[nxt] = f[nxt + 1]
    # UP rows: last ground feet before the run
    last_g = np.nan
    for k in range(n):
        if not same_prev[k]:
            last_g = np.nan
        if ph[k] == 0:
            last_g = f[k]
        elif ph[k] == 1:
            lvl[k] = last_g
    # DOWN rows (non-LAND): level of the landing that ends this run, if any
    k = n - 1
    nxt_lvl = np.nan
    while k >= 0:
        if not same_next[k]:
            nxt_lvl = np.nan
        if land[k]:
            nxt_lvl = f[k + 1]
        if ph[k] == 2 and not land[k]:
            lvl[k] = nxt_lvl
        if ph[k] != 2:
            nxt_lvl = np.nan
        k -= 1
    return dict(gk=gk, uk=uk, dk=dk, land=land, fg=fg, lvl=lvl, same_prev=same_prev, same_next=same_next)


def load(features=True, hidden=True, call=0):
    t, res = load_trace(call)
    if call == 0:
        lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
        loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
    else:  # call 001: port of the jump-phase locator / labels (loc001.py in this folder)
        lab = np.load(HERE / "labels001.npz")
        loc = np.load(HERE / "loc001.npz")
    L = per_trace_labels(t, lab, loc)
    z = np.load(ROOT / f"work/cache/feat_{call:03d}.npz")
    R = z["rows"]
    d = dict(t=t, res=res, R=R, call=call)
    ep_full = t["episode"]
    act_full = t["action"].astype(int)
    prev = np.full(len(ep_full), -1)
    prev[L["same_prev"]] = act_full[:-1][L["same_prev"][1:]]
    nxt = np.full(len(ep_full), -1)
    nxt[L["same_next"]] = act_full[1:][L["same_next"][:-1]]
    _, _, pos = stack_index(t)
    d.update(
        ep=ep_full[R], pos=pos[R], x=t["x_before"][R].astype(int), act=act_full[R], prev=prev[R], nxt=nxt[R],
        rnd=t["random"][R].astype(bool), qrec=t["q"][R].astype(np.float64), ph=lab["phase"][R],
        feet=loc["y"][R].astype(float), top=loc["top"][R].astype(float), m=loc["m"][R].astype(int),
        **{k: v[R] for k, v in L.items()})
    d["qmax"] = d["qrec"].max(1)
    d["reg"] = np.where(d["qmax"] <= 5, 0, np.where(d["qmax"] <= 50, 1, 2))  # 0 LOW 1 MID 2 HIGH
    d["timeout"] = np.isin(d["ep"], TIMEOUT_EPS)
    # map full-trace row index -> rebuilt index
    inv = np.full(len(ep_full), -1)
    inv[R] = np.arange(len(R))
    d["inv"] = inv
    d["feet_full"] = loc["y"].astype(float)
    d["ph_full"] = lab["phase"]
    if features:
        d["F"] = z["feat"]  # float16 (13053, 3136)
    if hidden:
        if call == 0:
            he = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
            assert np.array_equal(he["rows"], R)
            d["H"] = he["h"].astype(np.float64)
            d["Q"] = he["q"].astype(np.float64)
        else:  # recorded values (hidden float16, Q float32)
            d["H"] = t["hidden"][R].astype(np.float64)
            d["Q"] = t["q"][R].astype(np.float64)
    d["w"] = load_weights(ROOT / "base.npz") if call == 0 else load_weights(ROOT / "log/calls/001/weights.npz")
    return d


def categories(d):
    """Boolean masks (rebuilt-row space) for the target and must-not-fire sets."""
    ph, gk, uk = d["ph"], d["gk"], d["uk"]
    c = {}
    c["LAND"] = d["land"].copy()
    c["FG"] = d["fg"].copy()
    c["TARGET"] = c["LAND"] | c["FG"]
    c["G2"] = (ph == 0) & (gk == 2)                       # second ground row (don't care)
    c["G3+"] = (ph == 0) & (gk >= 3)                      # must not fire
    c["UP1-4"] = (ph == 1) & (uk >= 1) & (uk <= 4)        # must not fire (most important)
    c["UP5+"] = (ph == 1) & (uk >= 5)                     # must not fire
    c["DOWNmid"] = (ph == 2) & ~d["land"]                 # don't care (release while falling is harmless)
    c["NOFIRE"] = c["G3+"] | c["UP1-4"] | c["UP5+"]
    return c


def positions(d):
    m = d["m"]
    return {"SC": (m >= 100) & (m <= 140), "EDGE": m <= 8, "LEFT": (m > 8) & (m < 100), "RIGHT": m > 140}


def levels(d):
    lv = d["lvl"]
    return {"GND": (lv >= 68) & (lv <= 74), "ELEV": lv <= 66}


def auc_matrix(P, N, chunk=392):
    """Rank AUC P(pos > neg) + 0.5 P(tie) for every column (exact average-rank Mann-Whitney)."""
    P = np.asarray(P, np.float32)
    N = np.asarray(N, np.float32)
    npos, nneg = len(P), len(N)
    out = np.full(P.shape[1], np.nan)
    if npos == 0 or nneg == 0:
        return out
    for s in range(0, P.shape[1], chunk):
        X = np.concatenate([P[:, s:s + chunk], N[:, s:s + chunk]])
        n, p = X.shape
        order = np.argsort(X, axis=0, kind="stable")
        Xs = np.take_along_axis(X, order, 0)
        idx = np.broadcast_to(np.arange(n)[:, None], (n, p))
        newg = np.ones((n, p), bool)
        newg[1:] = Xs[1:] != Xs[:-1]
        start = np.maximum.accumulate(np.where(newg, idx, 0), axis=0)
        endg = np.ones((n, p), bool)
        endg[:-1] = Xs[1:] != Xs[:-1]
        end = np.minimum.accumulate(np.where(endg, idx, n - 1)[::-1], axis=0)[::-1]
        avg = (start + end) / 2.0 + 1.0
        ranks = np.empty_like(avg)
        np.put_along_axis(ranks, order, avg, 0)
        Rs = ranks[:npos].sum(0)
        out[s:s + chunk] = (Rs - npos * (npos + 1) / 2.0) / (npos * nneg)
    return out


def auc1(a, b):
    return float(auc_matrix(np.asarray(a, np.float64)[:, None], np.asarray(b, np.float64)[:, None])[0])


def fname(j):
    return f"c{j // 49}({(j % 49) // 7},{j % 7})"
