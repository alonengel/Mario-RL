"""Cache for calls 0-5 (valid rows = rows whose 4 pictures are recorded).
Writes cache_CALL.npz in this area: rows, pre4 (try4 Linear-7 pre-activations, all 512 units, float32), Q4 (try4 Q),
Qrec (Q of the network that played the call, recomputed; exactness check against the recorded q), dc1/dc2/dc3 (centre
distance of the detected ground Goombas ahead, pairs/goomba.py; nan if none).
Conv features: calls 0-4 are read from work/analysis/landing/feat_00N.npy (same valid rows; protected layers are the
same in every network); call 5 is computed here (feat_005.npy in this area).
Linear 7 / Linear 9 are applied with torch float32 exactly as in mario_tool.forward.
Usage: python work/analysis/pair2/q01_cache.py [CALL ...]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from q00_lib import HERE, ROOT, load_call, valid_rows, obs_for, features, nets, CALL_NET, CALLS, goomba_dc

torch.set_num_threads(8)
W = nets()
calls = [int(a) for a in sys.argv[1:]] or list(CALLS)
for call in calls:
    res, tr = load_call(call)
    rows = valid_rows(tr)
    lf = ROOT / "work" / "analysis" / "landing" / f"feat_{call:03d}.npy"
    if call <= 4 and lf.is_file():
        f = np.load(lf)
        lc = np.load(ROOT / "work" / "analysis" / "landing" / f"cache_{call:03d}.npz")
        assert np.array_equal(lc["rows"], rows), "landing feature rows differ"
        src = "landing/feat"
    else:
        obs = obs_for(tr, rows)
        f = features(W["base"], obs).astype(np.float32)
        np.save(HERE / f"feat_{call:03d}.npy", f)
        src = "computed"
    ft = torch.from_numpy(np.ascontiguousarray(f))
    out = {"rows": rows}
    with torch.no_grad():
        for name in ("try4", CALL_NET[call]):
            w = W[name]
            pre = F.linear(ft, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"]))
            q = F.linear(F.relu(pre), torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"]))
            if name == "try4":
                out["pre4"] = pre.numpy().astype(np.float32)
                out["Q4"] = q.numpy().astype(np.float32)
            if name == CALL_NET[call]:
                out["Qrec"] = q.numpy().astype(np.float32)
    qrec = tr["q"][rows]
    print(f"call {call} ({src}): {len(rows)} valid of {len(tr['episode'])} rows; network {CALL_NET[call]}: "
          f"max|Q-recorded| {np.abs(out['Qrec'] - qrec).max():.2e}; argmax agreement "
          f"{(out['Qrec'].argmax(1) == qrec.argmax(1)).mean():.5f}")
    if CALL_NET[call] == "try4":
        hrec = tr["hidden"][rows].astype(np.float32)
        print(f"   hidden check (try4 vs recorded float16): max abs diff {np.abs(np.maximum(out['pre4'], 0) - hrec).max():.3f}")
    # Goomba distances
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    n = len(rows)
    dcs = np.full((n, 3), np.nan)
    for k, r in enumerate(rows):
        ds = goomba_dc(tr["picture"][r], int(z["camera_x"][r]), z["mario_col_pred"][r], int(tr["x_before"][r]))
        ds = [v for v in ds if v > -12]
        for j, v in enumerate(ds[:3]):
            dcs[k, j] = v
    out["dc1"], out["dc2"], out["dc3"] = dcs[:, 0], dcs[:, 1], dcs[:, 2]
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", **out)
    pre = out["pre4"]
    print(f"   reserved units 3/8/9 max pre: {pre[:, 3].max():.3f} / {pre[:, 8].max():.3f} / {pre[:, 9].max():.3f}; "
          f"copy units 0/1/2/4/5/6/7/10/12 active rows: "
          + " ".join(str(int((pre[:, u] > 0).sum())) for u in (0, 1, 2, 4, 5, 6, 7, 10, 12)))
