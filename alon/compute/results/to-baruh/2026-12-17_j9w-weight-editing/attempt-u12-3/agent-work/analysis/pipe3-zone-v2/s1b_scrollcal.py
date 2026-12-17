"""Calibration: compare the panorama scroll S (jump-phase/pano.npz, call 000) with the pipe-zone scroll
(pipe-zone/mario_pos.npz, call 000) on the same rows, so that Goomba level x from S matches pipe-zone offsets."""
import numpy as np

from p3c import ROOT

S = np.load(ROOT / "work/analysis/jump-phase/pano.npz")["S"].astype(float)
mp = np.load(ROOT / "work/analysis/pipe-zone/mario_pos.npz")
sc = mp["scroll"]
ok = np.isfinite(sc)
d = sc[ok] - S[ok]
print("rows", ok.sum(), "pipe-zone scroll - pano S: percentiles 5/25/50/75/95", np.percentile(d, [5, 25, 50, 75, 95]).round(2))
gb = np.load(ROOT / "work/analysis/pipe-zone/goombas.npz")
print("pipe-zone goombas gx shape", gb["gx"].shape)
