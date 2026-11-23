"""MIOPEN_FIND_MODE=FAST fix test: seeds 0-2, each run twice (a, b) over 1M with the fix (main + PR #8 +
mario_common/gpu_repro.py), proposal settings, no --deterministic. Per seed: a vs b (metrics.csv and
eval.csv without time columns, every tensor of every checkpoint), final scores, speed; plus the PPO pair.
Checkpoints are loaded with weights_only=True.
"""
import os

import torch

from compare_p5 import csv_diff, final_score, out_of, tensors, totals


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
    ta, tb = f"fast1m_ddqn_s{seed}_a", f"fast1m_ddqn_s{seed}_b"
    a, b = out_of(ta), out_of(tb)
    print(f"\n== seed {seed}: {ta} vs {tb}")
    for name in ("metrics.csv", "eval.csv"):
        print("   " + csv_diff(a, b, name))
    n, bad = ckpts_identical(a, b)
    print(f"   checkpoints: {n - len(bad)}/{n} bit-identical (every tensor)" + (f"; differ: {bad[:5]}" if bad else ""))
    (xa, _), (xb, _) = totals(a), totals(b)
    print(f"   final score (pooled last 3 eval points): a {final_score(a)}  b {final_score(b)}")
    print(f"   train_steps_per_s: a {xa.get('train_steps_per_s')}  b {xb.get('train_steps_per_s')}; "
          f"wall_time_s a {xa.get('wall_time_s')}  b {xb.get('wall_time_s')}")
    d = out_of(f"det1m_ddqn_s{seed}_a")
    print(f"   vs det1m_ddqn_s{seed}_a (default MIOpen mode, --deterministic): " + csv_diff(d, a, "metrics.csv"))
