"""Shared helpers for the critic area (offline only; never plays, never runs mario_tool.py commands).

- NETS: names -> weight files (base, try1, try2, try3a)
- COPIES: the thresholded-copy units of steps 1-2: dest unit -> (source unit, threshold, {action: push})
- load(call): dict with trace columns for the valid rows, state-table columns, and the cache of c01_cache.py
- zone_of(x): coarse level zone names (level map from pits/, late/, pipezone/ reports)
- feats(obs): conv features (3136) of uint8 observations, exact (util.features)
- pre_from_feats(w, f, units): Linear-7 pre-activations of selected units (float64 accumulation of float32 inputs)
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
        "try3a": ROOT / "work" / "try3a.npz"}
CALL_NET = {0: "base", 1: "try1", 2: "try2", 3: "try3a"}
# dest unit: (source unit, threshold, pushes)
COPIES = {0: (153, 12.0, {4: 0.35}), 7: (367, 6.0, {2: 0.35}), 1: (189, 20.0, {3: 0.5}),
          2: (37, 16.5, {6: -1.0, 7: -1.0, 8: -1.0, 9: -1.0}), 10: (139, 12.0, {3: 2.0})}
COPY_NAME = {0: "C1(u0=153-12->RAB)", 7: "T1(u7=367-6->RA)", 1: "T2(u1=189-20->RB)",
             2: "T3(u2=37-16.5->-L)", 10: "T4(u10=139-12->RB)"}
SOURCES = [153, 367, 189, 37, 139]
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]

ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 714),
         ("P3", 714, 770), ("GAP34", 770, 880), ("P4", 880, 944), ("PIT1RUN", 944, 1104), ("PIT1", 1104, 1136),
         ("MID", 1136, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1424), ("BEYOND", 1424, 99999)]
ZNAMES = [z[0] for z in ZONES]


def zone_idx(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def nets():
    return {k: load_weights(v) for k, v in NETS.items()}


def load(call, with_state=True):
    res, tr = load_call(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    d = {"res": res, "rows": r, "call": call, "tr": tr}
    for k in ("episode", "step", "x_before", "action", "random", "q"):
        d[k] = tr[k][r]
    d["hid_rec"] = tr["hidden"][r].astype(np.float32)
    for k, v in c.items():
        d[k] = v
    if with_state:
        z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
        for k in ("on_ground", "airborne", "ascending", "descending", "a_held_prev", "a_run", "mario_row_bottom",
                  "mario_col", "mario_col_pred", "jump_start", "can_jump", "landing", "dy", "camera_x",
                  "mario_screen_x", "found", "blocked", "stuck_q", "prev_action", "dx", "dx_prev"):
            d[k] = z[k][r]
    d["ep_max"] = np.array([res["episodes"][int(e)]["max_x"] for e in d["episode"]])
    d["zone"] = zone_idx(d["x_before"])
    return d


def q_from_pre(w, pre):
    h = np.maximum(pre.astype(np.float64), 0.0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64)


def apref(q):
    return q[:, HA].max(1) - q[:, ~HA].max(1)


def feats(obs, w=None):
    w = w if w is not None else load_weights(NETS["base"])
    return features(w, obs)


def pre_from_feats(w, f, units=None):
    W = w["7.weight"].astype(np.float64)
    b = w["7.bias"].astype(np.float64)
    if units is None:
        return f.astype(np.float64) @ W.T + b
    units = list(units)
    return f.astype(np.float64) @ W[units].T + b[units]


def check_protected(w, b):
    return all(np.array_equal(w[k], b[k]) for k in PROTECTED)


def shift_cols(o, s, keep_rows=0):
    """Shift picture content right by s columns (float, linear interpolation, edge repeated) in all frames.
    Rows < keep_rows (the HUD) are left unchanged."""
    o = o.astype(np.float64)
    cols = np.arange(84) - s
    lo = np.clip(np.floor(cols).astype(int), 0, 83)
    hi = np.clip(lo + 1, 0, 83)
    f = cols - np.floor(cols)
    out = o[..., lo] * (1 - f) + o[..., hi] * f
    if keep_rows:
        out[..., :keep_rows, :] = o[..., :keep_rows, :]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def shift_rows(o, s, keep_rows=0):
    """Shift picture content down by s rows (float, linear interpolation, edge repeated); rows < keep_rows kept."""
    o = o.astype(np.float64)
    rows = np.arange(84) - s
    lo = np.clip(np.floor(rows).astype(int), 0, 83)
    hi = np.clip(lo + 1, 0, 83)
    f = (rows - np.floor(rows))[:, None]
    out = o[..., lo, :] * (1 - f) + o[..., hi, :] * f
    if keep_rows:
        out[..., :keep_rows, :] = o[..., :keep_rows, :]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
