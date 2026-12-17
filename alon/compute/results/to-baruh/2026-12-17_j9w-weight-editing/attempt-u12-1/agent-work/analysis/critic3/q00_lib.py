"""Shared helpers for the critic3 area (offline only; never plays, never runs mario_tool.py commands).

- NETS: names -> weight files (base, try1, try2, try3a, try3, try4)
- load(call): dict with trace columns for the valid rows, state-table columns and the cache of q01_cache.py
  (pre4 = try4 pre-activations of all 512 Linear-7 units; Q_try3, Q_try4 exact)
- zone_idx(x): level zones (critic2 zones; LATE split into KOOPA / X1800 / FAR)
- step-4 edits on top of try3 (work/make_try4.py):
    U12 : unit 12 = relu(pre227 - 16), 9.weight[6..9,12] = -3.0      (no braking on/over a tall pipe)
    G1R : unit 5 = relu(pre122 - 18.5) (+5.75 on R+B), unit 6 = relu(pre122 - 20.5) (-5.75 on R+B)
          -> capped ramp 5.75 * clip(pre122 - 18.5, 0, 2) on R+B (first-Goomba release at A-held landings)
- edit_term(d, name): the Q contribution of an edit on every cached row (so try4 - term = try4 without that edit)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
from util import load_call, load_weights, valid_rows, obs_for, qh, features, NAMES, write_png, montage  # noqa

SH = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
HL = np.isin(np.arange(12), [6, 7, 8, 9])
NETS = {"base": ROOT / "base.npz", "try1": ROOT / "work" / "try1.npz", "try2": ROOT / "work" / "try2.npz",
        "try3a": ROOT / "work" / "try3a.npz", "try3": ROOT / "work" / "try3.npz", "try4": ROOT / "work" / "try4.npz"}
CALL_NET = {0: "base", 1: "try1", 2: "try2", 3: "try3a", 4: "try3", 5: "try4"}
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
# copy units in try4: dest -> (source, threshold)
COPIES = {0: (153, 12.0), 7: (367, 6.0), 1: (189, 20.0), 2: (37, 16.5), 10: (139, 12.0), 4: (230, 31.0),
          12: (227, 16.0), 5: (122, 18.5), 6: (122, 20.5)}

ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 736),
         ("GAP34", 736, 898), ("P4", 898, 990), ("PIT1RUN", 990, 1104), ("PIT1", 1104, 1140),
         ("MID", 1140, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1440), ("PAIR", 1440, 1560),
         ("KOOPA", 1560, 1700), ("X1800", 1700, 1900), ("FAR", 1900, 99999)]
ZNAMES = [z[0] for z in ZONES]


def zone_idx(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def zname(x):
    return ZNAMES[int(zone_idx(np.array([x]))[0])]


def nets(names=None):
    names = names or list(NETS)
    return {k: load_weights(NETS[k]) for k in names}


STATE_KEYS = ("on_ground", "airborne", "ascending", "descending", "a_held_prev", "a_run", "mario_row_bottom",
              "mario_col", "mario_col_pred", "jump_start", "can_jump", "landing", "dy", "camera_x", "mario_screen_x",
              "found", "blocked", "prev_action", "dx", "dx_prev", "x_after", "mario_reliable", "steps_to_end",
              "since_progress", "x_max_so_far")


def load(call, with_state=True):
    res, tr = load_call(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    d = {"res": res, "rows": r, "call": call, "tr": tr}
    for k in ("episode", "step", "x_before", "action", "random", "q"):
        d[k] = tr[k][r]
    for k, v in c.items():
        d[k] = v
    if with_state:
        z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
        for k in STATE_KEYS:
            d[k] = z[k][r]
    d["ep_max"] = np.array([res["episodes"][int(e)]["max_x"] for e in d["episode"]])
    d["ep_len"] = np.array([res["episodes"][int(e)]["length"] for e in d["episode"]])
    d["zone"] = zone_idx(d["x_before"])
    d["row_of"] = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(d["episode"], d["step"]))}
    return d


def full_rows(call):
    """All trace rows (not only valid ones) with the state table, for game-level bookkeeping."""
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def apref(q):
    return q[:, HA].max(1) - q[:, ~HA].max(1)


def check_protected(w, b):
    return all(np.array_equal(w[k], b[k]) for k in PROTECTED)


W4 = None


def _w4():
    global W4
    if W4 is None:
        W4 = load_weights(NETS["try4"])
    return W4


def edit_term(d, name, pre=None):
    """Q contribution (n, 12) of a step-4 edit, from try4 pre-activations (float64)."""
    w = _w4()
    pre = d["pre4"] if pre is None else pre
    h = np.maximum(pre.astype(np.float64), 0)
    W9 = w["9.weight"].astype(np.float64)
    if name == "U12":
        return h[:, [12]] * W9[:, 12][None, :]
    if name == "G1R":
        return h[:, [5]] * W9[:, 5][None, :] + h[:, [6]] * W9[:, 6][None, :]
    if name == "STEP4":
        return edit_term(d, "U12", pre) + edit_term(d, "G1R", pre)
    raise ValueError(name)


def q_from_pre(w, pre):
    h = np.maximum(pre.astype(np.float64), 0.0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64)


def state_str(d, i):
    if d["on_ground"][i]:
        return "gnd"
    if d["ascending"][i]:
        return "asc"
    if d["descending"][i]:
        return "desc"
    if d["airborne"][i]:
        return "apex"
    return "?"


def shift_cols(o, s, keep_rows=0):
    """Shift picture content right by s columns (float, linear interpolation, edge repeated) in all frames.
    Rows < keep_rows (the HUD) are left unchanged. (Same as critic/crlib.shift_cols.)"""
    o = o.astype(np.float64)
    cols = np.arange(84) - s
    lo = np.clip(np.floor(cols).astype(int), 0, 83)
    hi = np.clip(lo + 1, 0, 83)
    f = cols - np.floor(cols)
    out = o[..., lo] * (1 - f) + o[..., hi] * f
    if keep_rows:
        out[..., :keep_rows, :] = o[..., :keep_rows, :]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
