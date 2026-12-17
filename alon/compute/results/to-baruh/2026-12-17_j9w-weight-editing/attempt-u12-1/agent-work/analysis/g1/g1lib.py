"""Shared helpers for the G1 area (offline only; never plays).

load_call_data(call): dict with trace columns for valid rows + state-table columns + try1 cache (Q1, H1, pre).
forward_q(w, call): exact Q and hidden of a weight dict on the valid rows of a call (via util.qh / mario_tool.forward);
  if only 9.* (and/or 7.* rows of units listed in `rows7`) changed, it is recomputed from the cached pre-activations.
situations(d): boolean masks of the situations used in the reports.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call, load_weights, valid_rows, obs_for, qh, NAMES  # noqa: E402

HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
A_ACT = [2, 4, 5, 7, 9]
SH = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
G1_DEATHS = [0, 7, 8, 11, 16, 27, 29]
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]


def try1():
    return load_weights(ROOT / "work" / "try1.npz")


def load_call_data(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    d = {"res": res, "rows": r, "call": call}
    for k in ("episode", "step", "x_before", "action", "random"):
        d[k] = tr[k][r]
    for k in ("on_ground", "airborne", "ascending", "descending", "a_held_prev", "a_run", "mario_row_bottom",
              "jump_start", "can_jump", "landing", "dy"):
        d[k] = z[k][r]
    d["Q1"], d["H1"], d["pre"] = c["Q1"].astype(np.float64), c["H1"], c["pre"]
    d["g1"] = d["Q1"].argmax(1)
    d["ep_max"] = np.array([res["episodes"][int(e)]["max_x"] for e in d["episode"]])
    d["tr"] = tr
    return d


def q_from_pre(w, pre):
    h = np.maximum(pre, 0.0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64), h


def forward_q(w, d, w_ref=None):
    """Q for weights w on the valid rows of call data d. If only 9.* differs from try1, Q is computed from the cached
    try1 pre-activations (float32, max |dQ| ~2e-5 against forward()). If any 7.* entry differs, the exact
    mario_tool.forward (util.qh) is run on all valid rows."""
    w_ref = w_ref if w_ref is not None else try1()
    for k in PROTECTED:
        assert np.array_equal(w[k], w_ref[k]), f"protected array {k} differs"
    dr = np.flatnonzero((w["7.weight"] != w_ref["7.weight"]).any(1) | (w["7.bias"] != w_ref["7.bias"]))
    if len(dr):
        q, h = qh(w, obs_for(d["tr"], d["rows"]))
        return q.astype(np.float64), h
    return q_from_pre(w, d["pre"].astype(np.float64))


def exact_check(w, d, n=600, seed=0):
    """Compare forward_q with the exact mario_tool.forward on a random subset of rows (max |dQ|)."""
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(d["rows"]), size=min(n, len(d["rows"])), replace=False))
    obs = obs_for(d["tr"], d["rows"][sel])
    q_exact, _ = qh(w, obs)
    q_fast, _ = forward_q(w, d)
    return float(np.abs(q_exact - q_fast[sel]).max())


def apref(q):
    return q[:, HA].max(1) - q[:, ~HA].max(1)


def situations(d):
    x = d["x_before"]
    g = d["on_ground"].astype(bool)
    air = d["airborne"].astype(bool)
    asc = d["ascending"].astype(bool)
    desc = d["descending"].astype(bool)
    stuck = d["Q1"].max(1) < 5
    aprev = d["a_held_prev"]
    gA = HA[d["g1"]]
    js = gA & (aprev == 0) & (g | d["landing"].astype(bool))      # greedy would start a jump here
    hold = gA & (aprev == 1) & air                                  # greedy keeps A in the air
    m = {
        "early hop starts x90-236": js & (x >= 90) & (x < 236) & ~stuck,
        "early air A x90-236": air & gA & (x >= 90) & (x < 236) & ~stuck,
        "G1 take-offs x236-262": js & (x >= 236) & (x <= 262) & ~stuck,
        "G1 climb A x250-330": asc & gA & (x >= 250) & (x < 330) & ~stuck,
        "G1 falling A x234-270": desc & gA & (x >= 234) & (x <= 270) & ~stuck,
        "G1 ground x255-310": g & (x >= 255) & (x <= 310) & ~stuck,
        "jump starts x>=330": js & (x >= 330) & ~stuck,
        "air A holds x>=330": hold & (x >= 330) & ~stuck,
        "all non-stuck x>=330": (x >= 330) & ~stuck,
        "stuck (qmax<5)": stuck,
        "all rows": np.ones(len(x), bool),
    }
    return m
