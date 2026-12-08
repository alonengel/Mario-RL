"""The control: for every scored edit of the agent, one random edit of the same size; the best one is kept.

Same size = in every array the same number of changed weights (at random places) and the same L2 norm of the change,
measured against the unedited network. Resumable: a try whose result exists is not played again."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import (DEV_SEED, evaluate_checkpoint, load_tool, read_attempt, read_manifest, sha256, to_checkpoint,
                     write_json)


def random_edit(base: dict, diff: dict, rng: np.random.Generator) -> dict:
    """diff: {array: {"changed", "l2", ...}} (mario_tool.diff_of)."""
    w = {k: v.copy() for k, v in base.items()}
    for k, d in diff.items():
        old = base[k].ravel()
        for _ in range(100):
            idx = rng.choice(old.size, size=d["changed"], replace=False)
            delta = rng.standard_normal(d["changed"])
            new = (old[idx] + delta * (d["l2"] / np.linalg.norm(delta))).astype(np.float32)
            got = np.linalg.norm(new.astype(np.float64) - old[idx])
            # a tiny change can vanish when rounded to float32: give exactly those weights a one-ulp change
            same = new == old[idx]
            new[same] = np.nextafter(old[idx][same], np.float32(np.inf))
            if abs(got - d["l2"]) <= 1e-3 * d["l2"]:
                break
        else:
            raise SystemExit(f"{k}: the edit is too small for float32 ({d}); cannot match its size at random")
        w[k].reshape(-1)[idx] = new  # a view of our own contiguous copy
    return w


def run(manifest, packet, out, seed: int = 0) -> dict:
    m, ckpt, base = read_manifest(manifest)
    attempt = read_attempt(packet, m, base)
    if not attempt:
        raise SystemExit(f"{packet}: no scored edits yet")
    tool, out = load_tool(packet), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tries = []
    for a in attempt:
        path, npz, pt = (out / f"try_{a['call']:03d}{ext}" for ext in (".json", ".npz", ".pt"))
        w = random_edit(base, a["diff"], np.random.default_rng([seed, a["call"]]))
        _, stats = tool.diff_of(w, base)
        if {k: s["changed"] for k, s in stats.items()} != {k: s["changed"] for k, s in a["diff"].items()}:
            raise SystemExit(f"call {a['call']}: the random edit has another size: {stats} vs {a['diff']}")
        want = {"seed": seed, "call": a["call"], "weights_sha": tool.weights_sha(w), "episodes": m["episodes"]}
        if path.is_file():
            rec = json.loads(path.read_text(encoding="utf-8"))
            if {k: rec[k] for k in want} != want:
                raise SystemExit(f"{path} is from another attempt or seed; use a new --out")
        else:
            np.savez_compressed(npz, **w)
            torch.save(to_checkpoint(ckpt, w, {"arm": "random", **want}), pt)
            agg = evaluate_checkpoint(pt, DEV_SEED, m["episodes"])["aggregate"]
            pt.unlink()  # a temporary copy; the .npz stays
            rec = {**want, "score": agg["max_x_mean"], "completion_rate": agg["completion_rate"],
                   "edit_size": stats, "agent_edit_size": a["diff"], "npz_sha256": sha256(npz)}
            write_json(path, rec)
        tries.append(rec)
        print(f"try for call {a['call']:03d}: random {rec['score']} (agent {a['score']})", flush=True)
    best = max(tries, key=lambda r: r["score"])
    summary = {"tries": len(tries), "seed": seed, "dev_seed": DEV_SEED, "best_call": best["call"],
               "best_score": best["score"], "agent_best_score": max(a["score"] for a in attempt), "records": tries}
    write_json(out / "summary.json", summary)
    print(f"best random edit {best['score']}, best agent edit {summary['agent_best_score']} "
          f"({len(tries)} tries each)")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="weight_editing.py random", description=__doc__)
    for f in ("--manifest", "--packet", "--out"):
        p.add_argument(f, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    run(a.manifest, a.packet, a.out, a.seed)
    return 0
