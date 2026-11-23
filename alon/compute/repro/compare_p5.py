"""Compare the PR #5 node runs with the old code: same-seed identity (logs without time columns, eval
episodes, checkpoint tensors), speed, and for the full-length runs the final score.

usage: python compare_p5.py [--full]   (--full adds the 1M-step repeats; they must have finished)
"""
import csv
import io
import json
import os
import statistics as st
import sys
import zipfile

import torch

# the node's run folders (git-ignored), next to this folder: alon/compute/node-private/
NODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "node-private")
AREA = os.path.join(NODE, "review-pr3-2026-11-20", "rocm-check", "pr3-area")  # restricted-start outputs
RUNS = os.path.join(NODE, "runs")  # archived runs


def out_of(tag):
    a = os.path.join(RUNS, tag, "out")
    return a if os.path.isdir(a) else os.path.join(AREA, tag, "writable", "out")


def timeless(path):
    rows = list(csv.DictReader(open(path, newline="")))
    drop = {k for k in (rows[0] if rows else {}) if "wall_time" in k or k.startswith("time/")}
    return [{k: v for k, v in r.items() if k not in drop} for r in rows]


def csv_diff(a, b, name):
    pa, pb = os.path.join(a, name), os.path.join(b, name)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return f"{name}: missing"
    ra, rb = timeless(pa), timeless(pb)
    for i, (x, y) in enumerate(zip(ra, rb)):
        if x != y:
            cols = [k for k in x if x.get(k) != y.get(k)]
            step = x.get("steps") or x.get("global_step") or x.get("train_step") or x.get("time/total_timesteps") or "?"
            return f"{name}: first difference at row {i} (step {step}) in {cols[:6]}"
    if len(ra) != len(rb):
        return f"{name}: first {min(len(ra), len(rb))} rows identical, lengths {len(ra)} vs {len(rb)}"
    return f"{name}: identical ({len(ra)} rows)"


def tensors(obj, prefix=""):
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from tensors(v, f"{prefix}[{i}]")


def load_ckpt(path):
    # our own run outputs (trusted): DDQN .pt holds config dicts too; PPO .zip is SB3 (policy.pth inside)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            return {"policy": torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=False),
                    "optimizer": torch.load(io.BytesIO(z.read("policy.optimizer.pth")), map_location="cpu",
                                            weights_only=False)}
    return torch.load(path, map_location="cpu", weights_only=False)


def ckpt_diff(a, b):
    names = sorted(f for f in os.listdir(a) if f.startswith("checkpoint_") and os.path.exists(os.path.join(b, f)))
    out = []
    for f in names:
        ta, tb = dict(tensors(load_ckpt(os.path.join(a, f)))), dict(tensors(load_ckpt(os.path.join(b, f))))
        common = sorted(set(ta) & set(tb))
        same = [k for k in common if ta[k].shape == tb[k].shape and torch.equal(ta[k], tb[k])]
        diff = [k for k in common if k not in same]
        maxd = max((float((ta[k].double() - tb[k].double()).abs().max()) for k in diff
                    if ta[k].shape == tb[k].shape and ta[k].is_floating_point()), default=0.0)
        only = len(set(ta) ^ set(tb))
        out.append(f"{f}: {len(same)}/{len(common)} tensors identical" + (f", max |diff| {maxd:.3g}" if diff else "")
                   + (f", {only} tensors in only one file" if only else ""))
    return out


def totals(out):
    s = json.load(open(os.path.join(out, "summary.json")))
    return s.get("totals", {}), s


def final_score(out):
    pts = {}
    for r in csv.DictReader(open(os.path.join(out, "eval.csv"), newline="")):
        if r.get("end_reason") != "stop_file":
            pts.setdefault(int(r["train_step"]), []).append(r)
    last = [r for s in sorted(pts)[-3:] for r in pts[s]]
    return round(st.fmean(int(r["max_x"]) for r in last), 1) if last else None


def compare(title, ta, tb, logs, full=False):
    a, b = out_of(ta), out_of(tb)
    print(f"\n== {title}\n   A = {ta}\n   B = {tb}")
    for name in logs:
        print("   " + csv_diff(a, b, name))
    if not full:
        for line in ckpt_diff(a, b):
            print("   " + line)
    (xa, sa), (xb, sb) = totals(a), totals(b)
    sp = "train_steps_per_s"
    print(f"   speed {sp}: A {xa.get(sp)}  B {xb.get(sp)}"
          + (f"  (B/A {xb[sp] / xa[sp]:.2f}x)" if xa.get(sp) and xb.get(sp) else "")
          + f"; wall_time_s A {xa.get('wall_time_s')} B {xb.get('wall_time_s')}")
    acts = (sb.get("config", {}).get("env") or {}).get("actions")
    if acts:
        print(f"   B summary actions: {acts}")
    if full:
        print(f"   final score (pooled last 3 eval points): A {final_score(a)}  B {final_score(b)}")


if __name__ == "__main__":
    D = ["metrics.csv", "eval.csv"]
    P = ["progress.csv", "metrics.csv", "eval.csv"]
    print("DDQN, seed 1, 30k steps, 4 side by side (p5d):")
    compare("control: old code twice", "p5id_ddqn_old_compact", "p5id_ddqn_old_compact_b", D)
    compare("#5 + our fixes vs old code", "p5id_ddqn_old_compact", "p5id_ddqn_pr5fix", D)
    compare("#5 + fixes with --fast-cores --torch-threads 1 vs #5 + fixes", "p5id_ddqn_pr5fix", "p5id_ddqn_pr5fix_fc_tt1", D)
    print("\nDDQN, seed 1, 30k steps, alone (p5e), original ReplayBuffer:")
    compare("#5 exactly as written vs old code (both pure buffer)", "p5id_ddqn_old_pure", "p5id_ddqn_pr5_pure", D)
    compare("our compact buffer vs pure buffer (old code)", "p5id_ddqn_old_pure", "p5id_ddqn_old_compact", D)
    print("\nPPO, seed 0, 50k steps, alone (p5f):")
    compare("control: old code twice", "p5id_ppo_old_a", "p5id_ppo_old_b", P)
    compare("#5 + fixes vs old code", "p5id_ppo_old_a", "p5id_ppo_pr5fix", P)
    compare("#5 + fixes with --fast-cores vs #5 + fixes", "p5id_ppo_pr5fix", "p5id_ppo_pr5fix_fc", P)
    if "--full" in sys.argv:
        print("\nFull length, 1M steps (earlier stage-2 run vs #5 + fixes):")
        compare("DDQN seed 1, --fast-cores", "stage2_ddqn_s1", "p5full_ddqn_s1_fc", D, full=True)
        compare("DDQN seed 2, --fast-cores --torch-threads 1", "stage2_ddqn_s2", "p5full_ddqn_s2_fc_tt1", D, full=True)
        compare("PPO seed 0, --fast-cores", "stage2_ppo_s0", "p5full_ppo_s0_fc", P, full=True)
