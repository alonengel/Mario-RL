"""Validate the adapted locator: call-000 output vs jump-phase loc.npz and pipe-zone goombas.npz; call-001 vs call-000
on the shared prefix of each episode (trajectories identical until the first changed decision)."""
import numpy as np

from p3c import HERE, ROOT, load_trace

L0 = np.load(HERE / "loc_000.npz")
L1 = np.load(HERE / "loc_001.npz")
J = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
P = np.load(ROOT / "work/analysis/jump-phase/pano.npz")
print("call0 S vs jump-phase S: equal", (L0["S"] == P["S"]).mean().round(4), " |dS|<=1", (np.abs(L0["S"] - P["S"]) <= 1).mean().round(4))
print("call0 feet y vs jump-phase y: equal", (L0["y"] == J["y"]).mean().round(4), " |dy|<=1", (np.abs(L0["y"] - J["y"]) <= 1).mean().round(4))
gb = np.load(ROOT / "work/analysis/pipe-zone/goombas.npz")["gx"]
ok = np.isfinite(gb[:, 0])
mine = L0["gx"]
dif = []
for i in np.flatnonzero(ok):
    a = gb[i][np.isfinite(gb[i])]
    b = mine[i][np.isfinite(mine[i])]
    if len(a) and len(b):
        for v in a:
            dif.append(np.min(np.abs(b - v)))
dif = np.array(dif)
print("goomba gx (mine vs pipe-zone) nearest |diff| percentiles 50/90/99", np.percentile(dif, [50, 90, 99]).round(2), "n", len(dif))
t0, _ = load_trace(0)
t1, _ = load_trace(1)
for e in range(30):
    r0 = np.flatnonzero(t0["episode"] == e)
    r1 = np.flatnonzero(t1["episode"] == e)
    n = min(len(r0), len(r1))
    same = (t0["action"][r0[:n]] == t1["action"][r1[:n]]) & (t0["x_before"][r0[:n]] == t1["x_before"][r1[:n]])
    k = int(np.argmin(same)) if not same.all() else n
    pic_same = (t0["picture"][r0[:k + 1]] == t1["picture"][r1[:k + 1]]).all(axis=(1, 2))
    dS = (L0["S"][r0[:k]] != L1["S"][r1[:k]]).sum()
    dy = (np.abs(L0["y"][r0[:k]] - L1["y"][r1[:k]]) > 1).sum()
    print(f"ep {e:2d}: identical actions+x for first {k} decisions (len0 {len(r0)}, len1 {len(r1)}); pictures identical {pic_same.all()} "
          f"through pos {k}; S differs {dS}, feet differ>1 {dy} in shared prefix")
