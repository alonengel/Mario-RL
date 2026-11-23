"""--deterministic over 1M: seeds 0-2, each run twice (a, b) with the flag (main + PR #8, proposal settings).
Per seed: a vs b (metrics.csv and eval.csv without time columns, every tensor of every checkpoint), then
both against the earlier same-seed runs without the flag (where they first differ), final scores, speed.
Checkpoints are loaded with weights_only=True (tensors and plain data only).
"""
import os

import torch

from compare_p5 import csv_diff, final_score, out_of, tensors, totals

D = ["metrics.csv", "eval.csv"]
EARLIER = {  # same seed, same settings, no --deterministic
    0: ["stage2_ddqn_s0"],
    1: ["stage2_ddqn_s1", "p5full_ddqn_s1_fc"],
    2: ["stage2_ddqn_s2", "p5full_ddqn_s2_fc_tt1", "det_ddqn_s2_on_a (200k, with flag)", "det_ddqn_s2_off_a (200k)"],
}


def ckpts_identical(a, b):
    names = sorted(f for f in os.listdir(a) if f.startswith("checkpoint_") and f.endswith(".pt")
                   and os.path.exists(os.path.join(b, f)))
    bad = []
    for f in names:
        ta = dict(tensors(torch.load(os.path.join(a, f), map_location="cpu", weights_only=True)))
        tb = dict(tensors(torch.load(os.path.join(b, f), map_location="cpu", weights_only=True)))
        if set(ta) != set(tb) or not all(torch.equal(ta[k], tb[k]) for k in ta):
            bad.append(f)
    return len(names), bad


for seed in (0, 1, 2):
    ta, tb = f"det1m_ddqn_s{seed}_a", f"det1m_ddqn_s{seed}_b"
    a, b = out_of(ta), out_of(tb)
    print(f"\n== seed {seed}: {ta} vs {tb}")
    for name in D:
        print("   " + csv_diff(a, b, name))
    n, bad = ckpts_identical(a, b)
    print(f"   checkpoints: {n - len(bad)}/{n} bit-identical (every tensor)" + (f"; differ: {bad[:5]}" if bad else ""))
    (xa, _), (xb, _) = totals(a), totals(b)
    print(f"   final score (pooled last 3 eval points): a {final_score(a)}  b {final_score(b)}")
    print(f"   train_steps_per_s: a {xa.get('train_steps_per_s')}  b {xb.get('train_steps_per_s')}; "
          f"wall_time_s a {xa.get('wall_time_s')}  b {xb.get('wall_time_s')}")
    for ref in EARLIER[seed]:
        tag = ref.split(" ")[0]
        r = out_of(tag)
        sc = final_score(r) if "200k" not in ref else "-"
        print(f"   vs {ref} (no-flag unless noted), final {sc}: " + csv_diff(r, a, "metrics.csv")
              + " | " + csv_diff(r, a, "eval.csv"))
