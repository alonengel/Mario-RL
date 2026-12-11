import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32)
W7, b7 = w["7.weight"], w["7.bias"]
PRE = Fe @ W7.T + b7            # pre-activations for decisions idx
np.save("work/pre_000.npy", PRE.astype(np.float32)); np.save("work/pre_idx_000.npy", idx)
x = t["x_before"][idx]; feet = np.load("work/feet_000.npy")[idx]
ground = feet >= 70; air = feet <= 67
conds = {
 "gnd pit1 far 1015-1045": ground & (x >= 1015) & (x <= 1045),
 "gnd pit1 near 1050-1100": ground & (x >= 1050) & (x <= 1100),
 "air pit1 1030-1110": air & (x >= 1030) & (x <= 1110),
 "gnd pit2 far 1295-1325": ground & (x >= 1295) & (x <= 1325),
 "gnd pit2 near 1330-1372": ground & (x >= 1330) & (x <= 1372),
 "air pit2 1320-1400": air & (x >= 1320) & (x <= 1400),
 "stuck pipe1 430-440": ground & (x >= 430) & (x <= 440),
 "stuck pipe3 716-728": ground & (x >= 716) & (x <= 728),
 "stuck pipe4 888-900": ground & (x >= 888) & (x <= 900),
 "gnd other": ground & ~(((x >= 990) & (x <= 1110)) | ((x >= 1280) & (x <= 1380))),
 "air other": air & ~(((x >= 990) & (x <= 1150)) | ((x >= 1280) & (x <= 1420))),
}
for u in [159, 483, 46, 478, 362, 489, 432]:
    print(f"unit {u}: " + " | ".join(f"{k.split(' ')[0]} {k.split(' ')[1]}{'' if len(k.split(' '))<3 else ' '+k.split(' ')[2]}: {PRE[c, u].mean():+.2f}" for k, c in conds.items()))
