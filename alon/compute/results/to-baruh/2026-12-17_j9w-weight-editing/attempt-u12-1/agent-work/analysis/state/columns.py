"""Print the columns of a state table with dtype and a few summary numbers. Usage: python columns.py CALL"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
z = dict(np.load(HERE / f"state_{call:03d}.npz"))
for k, v in z.items():
    print(f"{k:16s} {str(v.dtype):8s} {v.shape}")
f = z["found"]
print("found", round(f.mean(), 4), "extended", round((z["mario_extended"] != 0).mean(), 4),
      "nruns>1", round((z["mario_nruns"] > 1).mean(), 4), "extreme>0", round((z["mario_extreme"] > 0).mean(), 4))
print("exact_bg<1", round((z["exact_bg"] < 1).mean(), 4), "cam_ok", z["cam_ok"].mean(),
      "at_left_edge", round(z["at_left_edge"].mean(), 4), "bg_behind>0.5", round((z["bg_behind"] > 0.5).mean(), 4))
print("landing", round(z["landing"].mean(), 4), "blocked", round(z["blocked"].mean(), 4),
      "stuck_q", round(z["stuck_q"].mean(), 4), "jump_start", int(z["jump_start"].sum()))
ok = z["mario_reliable"]
off = np.abs(z["mario_col"] - z["mario_col_pred"])
h = z["mario_row_bottom"] - z["mario_row_top"] + 1
print("mario_reliable", round(ok.mean(), 4), "found & col off > 1.5", round((f & (off > 1.5)).mean(), 4),
      "run height histogram", np.bincount(h[f])[:17].tolist())
xb = z["x_before"]
for lo, hi in [(0, 100), (100, 600), (600, 620), (620, 700), (700, 760), (760, 900), (900, 1300), (1300, 4000)]:
    m = (xb >= lo) & (xb < hi)
    if m.any():
        print(f"x {lo:4d}-{hi:4d}: rows {int(m.sum()):5d} found {f[m].mean():.3f} reliable {ok[m].mean():.3f} "
              f"bg_behind>0.5 {(z['bg_behind'][m] > 0.5).mean():.3f} on_ground {z['on_ground'][m].mean():.3f}")
