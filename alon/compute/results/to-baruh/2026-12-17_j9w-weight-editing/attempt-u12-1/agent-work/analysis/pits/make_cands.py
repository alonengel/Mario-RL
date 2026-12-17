"""Write the pit candidates as full weight files (float32, all arrays) built on work/try1.npz.
Checks: protected arrays (0.*, 2.*, 4.*) bit-identical to base.npz; every array float32 and finite; the only entries
that differ from try1 are the 7.weight rows / 7.bias entries / 9.weight columns of the new units.
Usage: python make_cands.py"""
import numpy as np
from pitlib import load_weights, TRY1, ROOT, HERE
import cands

OUT = {"cand_p2out.npz": "P2OUT", "cand_edge.npz": "EDGE", "cand_p2both.npz": "P2BOTH", "cand_p2both_strong.npz": "P2BOTHS"}
base = load_weights(ROOT / "base.npz")
t1 = load_weights(TRY1)
for fn, name in OUT.items():
    spec = cands.CANDS[name]
    w = cands.build(t1, spec)
    for k in base:
        assert w[k].dtype == np.float32 and w[k].shape == base[k].shape and np.isfinite(w[k]).all(), k
        if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
            assert w[k].tobytes() == base[k].tobytes(), f"protected array {k} changed"
    units = [s[0] for s in spec]
    d7w = np.argwhere(w["7.weight"] != t1["7.weight"])
    d7b = np.flatnonzero(w["7.bias"] != t1["7.bias"])
    d9 = np.argwhere(w["9.weight"] != t1["9.weight"])
    assert set(d7w[:, 0]) <= set(units) and set(d7b) <= set(units) and set(d9[:, 1]) <= set(units)
    assert (w["9.bias"] == t1["9.bias"]).all()
    np.savez(HERE / fn, **w)
    print(f"{fn}: {name} {spec}")
    print(f"   vs try1: 7.weight {len(d7w)} entries (rows {sorted(set(d7w[:, 0].tolist()))}), 7.bias {d7b.tolist()}, "
          f"9.weight {len(d9)} entries; 9.bias unchanged; protected arrays identical to base.npz")
    for k, parent, T, push in spec:
        print(f"   unit {k}: 7.bias {w['7.bias'][k]:.4f} (= b7[{parent}] {t1['7.bias'][parent]:.4f} - {T}); 9.weight[:, {k}] nonzero: "
              + ", ".join(f"{a}={w['9.weight'][cands.ACTION[a], k]:+.2f}" for a in push))
