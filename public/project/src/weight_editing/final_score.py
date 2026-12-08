"""One arm's final score: 30 games on seed 1000, which neither the agent nor the control ever used.

Converts the network to checkpoint_final.pt (generalization.loaders and --init-from read it), checks it against the
original (protected layers unchanged) and scores that file. Each arm of a manifest is scored once: the result is also
noted next to the manifest (<manifest>.final.json). A control must match the packet's current attempt."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .common import (FINAL_EPISODES, FINAL_SEED, LEVEL, check_arrays, evaluate_checkpoint, read_attempt,
                     read_manifest, sha256, to_checkpoint, write_json)


def choose(args, m: dict, base: dict) -> tuple[dict, dict]:
    """(arrays, where they came from)."""
    if args.base:
        return base, {"arm": "base"}
    if args.packet:
        attempt = read_attempt(args.packet, m, base)
        if not attempt:
            raise SystemExit(f"{args.packet}: no scored edits")
        best = max(attempt, key=lambda a: a["score"])
        return best["weights"], {"arm": "agent", "call": best["call"], "kind": best["kind"],
                                 "dev_score": best["score"], "tries": len(attempt)}
    path, note = args.npz, {"arm": "file"}
    if args.random:
        s = json.loads((Path(args.random) / "summary.json").read_text(encoding="utf-8"))
        attempt = read_attempt(args.attempt or m["packet"], m, base)
        if (s["source_sha256"] != m["checkpoint_sha256"] or s["agent_shas"] != [a["weights_sha"] for a in attempt]):
            raise SystemExit(f"{args.random} is not a control of this attempt as it is now; run it again")
        path = Path(args.random) / f"try_{s['best_call']:03d}.npz"
        rec = next(r for r in s["records"] if r["call"] == s["best_call"])
        if sha256(path) != rec["npz_sha256"]:
            raise SystemExit(f"{path} is not the network that was scored")
        note = {"arm": f"random-{s['kind']}", "call": s["best_call"], "dev_score": s["best_score"], "tries": s["tries"],
                "seed": s["seed"]}
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, {**note, "npz_sha256": sha256(path)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="weight_editing.py final", description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True, help="new folder, one per arm")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", action="store_true", help="the unedited network")
    g.add_argument("--packet", help="the agent's edit with the best seed-3000 score")
    g.add_argument("--random", help="random_control's --out: its best edit")
    g.add_argument("--npz", help="one given network")
    p.add_argument("--attempt", help="with --random: the packet, if it is no longer where it was built")
    args = p.parse_args(argv)
    out = Path(args.out)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out} already has a final score; it is measured once")
    m, ckpt, base = read_manifest(args.manifest)
    arrays, note = choose(args, m, base)
    done_path = Path(args.manifest).with_suffix(".final.json")
    done = json.loads(done_path.read_text(encoding="utf-8")) if done_path.is_file() else {}
    key = note["arm"] + (f":{note['npz_sha256']}" if note["arm"] == "file" else "")
    if key in done:
        raise SystemExit(f"{key} already has a final score ({done[key]}); it is measured once")
    check_arrays(arrays, base, m["editable"])
    note["source_sha256"] = m["checkpoint_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    pt = out / "checkpoint_final.pt"
    torch.save(to_checkpoint(ckpt, arrays, note), pt)
    res = evaluate_checkpoint(pt, FINAL_SEED, FINAL_EPISODES)
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0]))
        w.writeheader()
        w.writerows(res["rows"])
    agg = res["aggregate"]
    write_json(out / "summary.json", {**note, "level": LEVEL, "checkpoint_sha256": sha256(pt),
                                      "protocol": res["protocol"], "aggregate": agg,
                                      "fast_layers": bool(ckpt["config"].get("fast_layers"))})
    write_json(done_path, {**done, key: {"out": str(out.resolve()), "score": agg["max_x_mean"]}})
    print(f"{note['arm']}: mean max_x {agg['max_x_mean']}, median {agg['max_x_median']}, "
          f"finished {agg['completion_rate']:.2f} -> {pt.resolve()}")
    return 0
