"""Shared helpers for the critic2 area (offline only; never plays, never runs mario_tool.py commands).

- NETS: names -> weight files (base, try1, try2, try3a, try3)
- load(call): dict with trace columns for the valid rows, state-table columns and the cache of k01_cache.py
- zone_idx(x): level zones (level map from the pits/, late/, pipezone/, gap23/ reports)
- edits of step 3 (on top of try2):
    E122: 9.weight[5,122] += 0.6      (unit 122 votes A)
    E10 : 9.weight[3,10] 2.0 -> 10.0  (protects unit 10's R+B release)
    E4  : unit 4 = relu(pre230 - 31), 9.weight[6..9,4] = -2.0 (no Left in the descent behind a tall pipe)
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
        "try3a": ROOT / "work" / "try3a.npz", "try3": ROOT / "work" / "try3.npz"}
CALL_NET = {0: "base", 1: "try1", 2: "try2", 3: "try3a", 4: "try3"}
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
# copy units in try3: dest -> (source, threshold)
COPIES = {0: (153, 12.0), 7: (367, 6.0), 1: (189, 20.0), 2: (37, 16.5), 10: (139, 12.0), 4: (230, 31.0)}

ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 736),
         ("GAP34", 736, 898), ("P4", 898, 990), ("PIT1RUN", 990, 1104), ("PIT1", 1104, 1140),
         ("MID", 1140, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1440), ("PAIR", 1440, 1560),
         ("LATE", 1560, 99999)]
ZNAMES = [z[0] for z in ZONES]


def zone_idx(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def nets(names=None):
    names = names or list(NETS)
    return {k: load_weights(NETS[k]) for k in names}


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
        for k in ("on_ground", "airborne", "ascending", "descending", "a_held_prev", "a_run", "mario_row_bottom",
                  "mario_col", "jump_start", "can_jump", "landing", "dy", "camera_x", "mario_screen_x", "found",
                  "blocked", "prev_action", "dx", "dx_prev", "x_after", "mario_reliable", "steps_to_end"):
            d[k] = z[k][r]
    d["ep_max"] = np.array([res["episodes"][int(e)]["max_x"] for e in d["episode"]])
    d["ep_len"] = np.array([res["episodes"][int(e)]["length"] for e in d["episode"]])
    d["zone"] = zone_idx(d["x_before"])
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
