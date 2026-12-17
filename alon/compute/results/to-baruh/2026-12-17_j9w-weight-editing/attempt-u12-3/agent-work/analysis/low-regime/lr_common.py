"""Shared helpers for the low-regime analysis (offline only; no game play)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))

from common import NAMES, load_trace, load_weights, stack_index  # noqa: E402

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
PIPES = {"p1": 434, "p2": 594, "p3": 722, "p4": 898}  # approximate x where Mario is blocked by each pipe


def basic():
    """Trace dict, result dict, weights and derived per-row arrays."""
    t, res = load_trace(0)
    w = load_weights(ROOT / "base.npz")
    ep = t["episode"].astype(int)
    n = len(ep)
    _, valid, pos = stack_index(t)
    eplen = np.zeros(n, int)
    epmax = np.zeros(n, int)
    runmax = np.zeros(n, int)
    epend = np.empty(n, object)
    for r in res["episodes"]:
        e = r["episode"]
        rows = np.flatnonzero(ep == e)
        eplen[rows] = len(rows)
        epmax[rows] = r["max_x"]
        epend[rows] = r["end"]
        runmax[rows] = np.maximum.accumulate(t["x_before"][rows])
    tte = eplen - pos  # decisions until the end of the episode (1 = last decision)
    q = t["q"].astype(np.float64)
    d = dict(t=t, res=res, w=w, ep=ep, pos=pos, valid=valid, eplen=eplen, epmax=epmax, epend=epend,
             runmax=runmax, tte=tte, x=t["x_before"].astype(int), q=q, qmax=q.max(1), act=t["action"].astype(int),
             rnd=t["random"].astype(bool), h=t["hidden"].astype(np.float32), n=n)
    # dx: x change caused by the previous decision (x_before(i) - x_before(i-1)), 0 at episode start
    dx = np.zeros(n, int)
    same = np.r_[False, ep[1:] == ep[:-1]]
    dx[same] = d["x"][1:][same[1:]] - d["x"][:-1][same[1:]]
    d["dx"] = dx
    # x change caused by THIS decision (x_before(i+1) - x_before(i)), 0 at episode end
    dxn = np.zeros(n, int)
    nxt = np.r_[ep[1:] == ep[:-1], False]
    dxn[nxt] = d["x"][1:][nxt[:-1]] - d["x"][:-1][nxt[:-1]]
    d["dxn"] = dxn
    prev_act = np.full(n, -1)
    prev_act[same] = d["act"][:-1][same[1:]]
    d["prev_act"] = prev_act
    return d


def situations(d, death_win=10, pipe_tol=6, move_tol=2, retreat_gap=12):
    """Partition every row into sub-situations (precedence: death > pipe > retreat > other).

    death  : last `death_win` decisions of an episode that ended with 'died'
    pipe   : x within pipe_tol of a pipe-base position (594, 722, 898; 434 kept separately) and |dx| <= move_tol
    retreat: x at least `retreat_gap` px left of the running max x of the episode so far
    other  : everything else
    """
    n = d["n"]
    lab = np.full(n, "other", object)
    pipe_name = np.full(n, "", object)
    for k, px in PIPES.items():
        near = np.abs(d["x"] - px) <= pipe_tol
        pipe_name[near] = k
    is_pipe = (pipe_name != "") & (pipe_name != "p1") & (np.abs(d["dx"]) <= move_tol)
    is_retreat = d["x"] <= d["runmax"] - retreat_gap
    is_death = (d["epend"] == "died") & (d["tte"] <= death_win)
    lab[is_retreat] = "retreat"
    lab[is_pipe] = "pipe"
    lab[is_death] = "death"
    return lab, pipe_name


def regime(qmax):
    return np.where(qmax <= 5, "low", np.where(qmax <= 50, "mid", "high"))
