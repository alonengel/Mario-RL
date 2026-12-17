"""Build the landing-area candidates on top of step 3 (work/try3.npz). Full float32 weight sets, all arrays; the protected
arrays stay bit-identical to base.npz (asserted). Dead units used: 3 (cand_L139M), 5 and 6 (cand_G1R); their
pre-activations are < 0 in every recorded observation of calls 0-4 under try3 (la01_cache.py).

cand_L139M  (the design asked for: a restricted copy of unit 139 to Mario's cells, pushing R+B)
  unit 3: 7.weight[3] = 7.weight[139] restricted to grid rows 5-6 x cols 1-4 (the 8 cells under Mario when he stands on
          the ground at picture col ~36-43; all 64 channels of those cells kept, the other 41 cells zeroed)
          7.bias[3] = 7.bias[139] - T, T = -1.0  (i.e. h3 = relu(pre139_M + 1.0))
          9.weight[:,3] = 0; 9.weight[R+B,3] = +1.5
  T = -1.0 sits at the upper decile of the copy at A-held landings (q90 -1.69 / -0.80 at A-held / A-released landings),
  so the unit fires on the upper ~10-15% of landings; w = 1.5 makes the largest recorded landing activation (2.32 + 1.0 =
  3.3) push 5.0 on R+B: releases A-held landings with RB_need <= ~2-5, keeps take-offs with a_pref above ~5.
cand_G1R  (a first-Goomba-only F2 release built from the Goomba-ahead unit 122; NOT a landing detector)
  unit 5: relu(pre122 - 18.5)   unit 6: relu(pre122 - 20.5)   (7.weight rows = 7.weight[122], biases b122 - T)
  9.weight[R+B,5] = +P/2, 9.weight[R+B,6] = -P/2, P = 11.5 -> R+B push = P/2 * clip(pre122 - 18.5, 0, 2): 0 below 18.5,
  a ramp to the full P = 11.5 at pre122 >= 20.5.
  T1 = 18.5 is above every recorded take-off row (can_jump, try3 presses A; max 18.36) and every K1-K3 hold row of
  calls 0-4; T2 = 20.5 is below every recorded first-Goomba A-held landing of the x-182/202 hops (20.58 - 24.25).
  P = 11.5: release at the landing needs P > RB_need there (6.31 / 8.42 / 10.36 in eps 27 / 8 / 0), and the press one
  decision later needs P < RB_need there (13.34 - 16.51): step 3's P1 vote (+0.6 * h122 on A) grows by ~3-5 per decision
  as the Goomba comes closer, so the capped push releases once and then loses to the network's own A press.
Usage: python work/analysis/landing/la16_make.py"""
import numpy as np

from lalib import HERE, ROOT, NETS, load_weights, check_protected

base = load_weights(ROOT / "base.npz")
t3 = load_weights(NETS["try3"])


def save(name, w):
    for k, v in w.items():
        assert v.dtype == np.float32 and v.shape == base[k].shape, k
        assert np.isfinite(v).all(), k
    assert set(w) == set(base)
    assert check_protected(w, base)
    np.savez(HERE / f"cand_{name}.npz", **w)
    d = {}
    for k in w:
        idx = np.flatnonzero(w[k].ravel() != t3[k].ravel())
        if idx.size:
            dd = w[k].ravel()[idx].astype(np.float64) - t3[k].ravel()[idx]
            d[k] = (idx.size, float(np.sqrt((dd ** 2).sum())))
    print(f"cand_{name}: changed vs try3: " + ", ".join(f"{k} {n} entries (L2 {l2:.2f})" for k, (n, l2) in d.items()))


# ---- cand_L139M
w = {k: v.copy() for k, v in t3.items()}
mask = np.zeros((7, 7), np.float32)
mask[5:7, 1:5] = 1.0
row = (t3["7.weight"][139].reshape(64, 7, 7) * mask[None]).reshape(-1).astype(np.float32)
w["7.weight"][3, :] = row
w["7.bias"][3] = t3["7.bias"][139] - np.float32(-1.0)
w["9.weight"][:, 3] = 0.0
w["9.weight"][3, 3] = np.float32(1.5)
save("L139M", w)

# ---- cand_G1R
w = {k: v.copy() for k, v in t3.items()}
P = np.float32(11.5)
for u, T, sgn in ((5, 18.5, 1.0), (6, 20.5, -1.0)):
    w["7.weight"][u, :] = t3["7.weight"][122, :]
    w["7.bias"][u] = t3["7.bias"][122] - np.float32(T)
    w["9.weight"][:, u] = 0.0
    w["9.weight"][3, u] = np.float32(sgn) * P / np.float32(2.0)
save("G1R", w)
