"""Build the recommended step-2 network (try1 + P1pit) and the alternative (try1 + P1pit + E137) in this folder, check
them against the pit1 analyst's file, and verify with the exact forward() of mario_tool (via common.run_forward) on
call-001 rows: Q agreement with the offline h @ W9 computation and the argmax on the critical rows.
No game play: forward() only."""
import numpy as np
from syn2 import HERE, ROOT, HAS_A, SHORT, W_TRY1, load, apply, find, load_weights
from common import run_forward
from s3_eval import E

base = load_weights(ROOT / "base.npz")
for name, fname in (("P1pit", "cand_step2_P1pit.npz"), ("P1pit+E137", "cand_alt_P1pit_E137.npz")):
    w = {k: v.copy() for k, v in W_TRY1.items()}
    for arr, idx, dl in E[name]:
        w[arr][idx] = np.float32(w[arr][idx] + np.float32(dl))
    assert all(v.dtype == np.float32 for v in w.values())
    np.savez(HERE / fname, **w)
    diffs = {k: int((w[k] != W_TRY1[k]).sum()) for k in w}
    vs_base = {k: (int((w[k] != base[k]).sum()), float(np.sqrt(((w[k].astype(np.float64) - base[k]) ** 2).sum())))
               for k in w if (w[k] != base[k]).any()}
    prot = all(np.array_equal(w[k], base[k]) for k in w if k not in ("7.weight", "7.bias", "9.weight", "9.bias"))
    print(f"\n{fname}: entries changed vs try1 {sum(diffs.values())} {[(k, v) for k, v in diffs.items() if v]}; "
          f"vs base {vs_base}; protected layers equal base: {prot}")
    for arr, idx, dl in E[name]:
        print(f"   {arr}{list(idx)}: try1 {W_TRY1[arr][idx]:+.4f} -> {w[arr][idx]:+.4f}")
    if name == "P1pit":
        other = load_weights(ROOT / "work/analysis/pit1/cand_P1_edgepress.npz")
        print("   identical to work/analysis/pit1/cand_P1_edgepress.npz:", all(np.array_equal(other[k], w[k]) for k in w))
    # exact forward on call-001 rows
    d = load(1)
    t = d["t"]
    crit = [(16, 1082, None), (16, 1093, None), (18, 1096, None), (8, 1081, None), (8, 1091, None), (15, None, 118),
            (7, 1039, None), (3, 1491, 185), (16, 270, 25), (7, 276, 28), (9, 520, None)]
    js = []
    for e, x, pos in crit:
        j = find(d, e, x, pos)
        js.append(j[0] if isinstance(j, list) else j)
    rng = np.random.default_rng(1)
    sample = np.unique(np.r_[js, rng.choice(len(d["rows"]), 600, replace=False)])
    rows, q, h = run_forward(w, t, d["rows"][sample])
    W9, b9 = apply(E[name])
    q_off = d["h"][sample] @ W9.T + b9
    print(f"   exact forward vs offline on {len(sample)} call-001 rows: max |dQ| {np.abs(q - q_off).max():.2e}, "
          f"argmax agreement {(q.argmax(1) == q_off.argmax(1)).mean():.4f}")
    pos_of = {int(j): i for i, j in enumerate(sample)}
    for (e, x, p), j in zip(crit, js):
        qq = q[pos_of[j]]
        a = int(qq.argmax())
        srt = np.sort(qq)
        print(f"   ep {e:2d} pos {d['pos'][j]:3d} x {d['x'][j]:4d}: try1 {SHORT[d['a_ref'][j]]:>3s} -> edited {SHORT[a]:>3s} "
              f"(lead {srt[-1] - srt[-2]:.2f}; A-action {bool(HAS_A[a])})")
