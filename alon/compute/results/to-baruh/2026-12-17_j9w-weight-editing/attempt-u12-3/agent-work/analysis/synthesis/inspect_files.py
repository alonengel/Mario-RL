import numpy as np

files = ["work/analysis/jump-phase/labels.npz", "work/analysis/jump-phase/loc.npz",
         "work/analysis/low-regime/partition.npz", "work/analysis/low-regime/geometry.npz",
         "work/analysis/low-regime/hidden_exact.npz", "work/analysis/low-regime/edit_rows.npz",
         "work/analysis/pipe-zone/mario_pos.npz", "work/analysis/pipe-zone/goombas.npz",
         "work/analysis/first-goomba/s2_rows.npz", "work/analysis/first-goomba/s4_det.npz"]
for f in files:
    try:
        z = np.load(f, allow_pickle=True)
        print(f)
        for k in z.files:
            a = z[k]
            print("   ", k, a.dtype, a.shape, (a[:5] if a.ndim == 1 else ""))
    except Exception as e:
        print(f, "ERR", e)
for f in ["work/analysis/low-regime/sub.npy", "work/analysis/pipe-zone/collapse_events.npy",
          "work/analysis/first-goomba/twins.npy", "work/analysis/first-goomba/s4_dist.npy",
          "work/analysis/first-goomba/s4_phase.npy", "work/alive_units.npy"]:
    a = np.load(f, allow_pickle=True)
    print(f, a.dtype, a.shape, a[:10])
