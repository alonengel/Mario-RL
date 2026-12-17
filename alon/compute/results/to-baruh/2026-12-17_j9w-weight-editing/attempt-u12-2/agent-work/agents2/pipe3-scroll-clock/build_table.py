"""Per-decision table for traces 000-002: camera, scroll in the stack, Mario height, detector inputs, Q of the
producing net and of the current net (steps/02). Saved to table_CCC.npz in my folder."""
import numpy as np

from common import CUR, ME, NETS, camera, heights, load_call, load_w, qh

wcur = load_w(CUR)
wbase = load_w(NETS[0])
for c in (0, 1, 2):
    d = load_call(c)
    feat = d["feat"]
    cam, cam_obs = camera(d)
    hgt = heights(d, cam)
    scroll = cam - cam[d["idx"][:, 0]]
    scroll1 = cam - cam[d["idx"][:, 2]]  # newest vs previous picture
    wprod = load_w(NETS[c])
    qp, hp, zp = qh(wprod, feat)
    qc, hc, zc = qh(wcur, feat)
    S3 = feat[:, 2538] + feat[:, 2530] + feat[:, 1214]
    np.savez(ME / f"table_{c:03d}.npz", cam=cam, cam_obs=cam_obs, height=hgt, scroll=scroll, scroll1=scroll1,
             qp=qp, qc=qc, hc=hc.astype(np.float32), zc=zc.astype(np.float32), S3=S3, f2392=feat[:, 2392])
    rec = d["q"]
    ex = d["exact"]
    print(f"call {c}: rows {len(cam)}, exact {ex.sum()}, max |qp - recorded q| on exact rows "
          f"{np.abs(qp[ex] - rec[ex]).max():.3f}, greedy agreement "
          f"{(qp[ex].argmax(1) == rec[ex].argmax(1)).mean():.4f}; cam_obs found {np.isfinite(cam_obs).sum()}, "
          f"height known {np.isfinite(hgt).sum()}")
