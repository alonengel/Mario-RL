"""The controls: for every different network the agent scored, one random edit of the same size; the best is kept.

Same size = in every array the same number of changed weights and the same L2 norm of the change, measured against
the unedited network. Two kinds, because equal size does not mean equal effect:
  scattered   random weights, random changes
  structured  the agent's own changes, moved to random units and input features, with a random sign per hidden unit.
              An edit of one whole unit stays an edit of one whole unit; only WHICH unit and which way is random.
Write from zero (arm C2): there is no trained network to disturb. A scattered network almost always ignores the map and
plays one action, so it only shows that the score is not free. Moving units or flipping signs would either rename units
or silence them, so structured is the agent's own network looking at the wrong places: the 9 positions inside the
first convolution's 3x3 filters and the 56 cells of the last convolution's output are shuffled (one shuffle each, for
all filters). Same weights, same size. (The cells alone are not enough: "a wall next to Mario, anywhere" survives it.)
Every record also has action_flips: the share of 500 fixed pictures where the edit changes the chosen action (from zero: where it jumps; 0 or 1 = one action only), for the
agent's edit and for the random one. Read the scores together with it.
Resumable: a try whose result exists is not played again."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import action_set

from .common import (DEV_SEED, evaluate_checkpoint, frozen, is_zero, load_tool, read_attempt, read_manifest, sha256, to_checkpoint,
                     write_json)


def random_edit(base: dict, diff: dict, rng: np.random.Generator) -> dict:
    """diff: {array: {"changed", "l2", ...}} (mario_tool.diff_of)."""
    w = {k: v.copy() for k, v in base.items()}
    for k, d in diff.items():
        old = base[k].ravel()
        best = None
        for _ in range(100):
            idx = rng.choice(old.size, size=d["changed"], replace=False)
            delta = rng.standard_normal(d["changed"])
            new = (old[idx] + delta * (d["l2"] / np.linalg.norm(delta))).astype(np.float32)
            # a tiny change can vanish when rounded to float32: give exactly those weights a one-ulp change
            same = new == old[idx]
            new[same] = np.nextafter(old[idx][same], np.float32(np.inf))
            off = abs(np.linalg.norm(new.astype(np.float64) - old[idx]) - d["l2"])
            if best is None or off < best[0]:
                best = (off, idx, new)
            if off <= 1e-3 * d["l2"]:
                break
        _, idx, new = best  # a change near float32's precision may not match exactly: edit_size shows it
        w[k].reshape(-1)[idx] = new  # a view of our own contiguous copy
    return w


def structured_edit(base: dict, agent: dict, rng: np.random.Generator) -> dict:
    """The agent's changes on randomly chosen units: one shuffle of the hidden units shared by the layers around
    them, one of the input features, the actions shuffled, and a random sign per hidden unit."""
    if is_zero(base) and "0.code_mean" in base:  # write from zero on our code (J14): the network reads the wrong numbers
        new = {k: v.copy() for k, v in agent.items()}
        new["1.weight"] = np.ascontiguousarray(agent["1.weight"][:, rng.permutation(agent["1.weight"].shape[1])])
        return new
    if is_zero(base):  # write from zero
        new, places, cells = {k: v.copy() for k, v in agent.items()}, rng.permutation(9), rng.permutation(56)
        for k, shape, p in (("1.weight", (32, 16, 9), places), ("6.weight", (512, 64, 56), cells)):
            new[k] = np.ascontiguousarray(agent[k].reshape(shape)[:, :, p].reshape(agent[k].shape))
        return new
    streams = ([("7", "9")] if "9.weight" in base else [("6", "8")] if "8.weight" in base else
               [("7.value.0", "7.value.2"), ("7.advantage.0", "7.advantage.2")])
    features = rng.permutation(base[f"{streams[0][0]}.weight"].shape[1])
    new = {k: v.copy() for k, v in base.items()}
    for first, last in streams:
        d = {f"{n}.{p}": agent[f"{n}.{p}"].astype(np.float64) - base[f"{n}.{p}"]
             for n in (first, last) for p in ("weight", "bias")}
        n_hidden, n_out = d[f"{first}.weight"].shape[0], d[f"{last}.weight"].shape[0]
        units, outs = rng.permutation(n_hidden), rng.permutation(n_out)
        sign = rng.choice([-1.0, 1.0], n_hidden)
        moved = {f"{first}.weight": d[f"{first}.weight"][units][:, features] * sign[:, None],
                 f"{first}.bias": d[f"{first}.bias"][units] * sign,
                 f"{last}.weight": d[f"{last}.weight"][outs][:, units] * sign,
                 f"{last}.bias": d[f"{last}.bias"][outs] * rng.choice([-1.0, 1.0])}
        for k, m in moved.items():
            v = (base[k] + m).astype(np.float32)
            lost = (m != 0) & (v == base[k])
            v[lost] = np.nextafter(base[k][lost], np.float32(np.inf))
            new[k] = v
    return new


def probe_pictures(pt, n: int = 500, zero: bool = False) -> torch.Tensor:
    """States the unedited network meets on 1-1 (not the test games)."""
    from baseline_ddqn.env import make_env
    from generalization.loaders import load_checkpoint

    policy, rng, pics = load_checkpoint(pt, "cpu"), np.random.default_rng(4000), []
    grid = zero  # the all-zero network does not move: random play sees more of the level
    env = make_env("1-1", obs_type=policy.obs_type)
    obs, _ = env.reset(seed=4000)
    while len(pics) < n:
        pics.append(np.asarray(obs).copy())
        a = int(rng.integers(len(action_set.current()))) if grid or rng.random() < 0.2 else int(policy(obs))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    return torch.from_numpy(np.stack(pics))


def run(manifest, packet, out, seed: int = 0, kind: str = "scattered") -> dict:
    m, ckpt, base = read_manifest(manifest)
    attempt = read_attempt(packet, m, base)
    if not attempt:
        raise SystemExit(f"{packet}: no scored edits yet")
    tool, out = load_tool(packet), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pictures = probe_pictures(m["checkpoint"], zero=is_zero(base))

    @torch.no_grad()
    def actions(w: dict) -> torch.Tensor:
        return tool.forward({k: torch.from_numpy(v.copy()) for k, v in w.items()}, pictures.clone())[0].argmax(1)

    base_actions = actions(base)

    def flips(w: dict) -> float:
        return round((actions(w) != base_actions).float().mean().item(), 4)

    tries = []
    for a in attempt:
        path, npz, pt = (out / f"try_{a['call']:03d}{ext}" for ext in (".json", ".npz", ".pt"))
        rng = np.random.default_rng([seed, a["call"]])
        w = random_edit(base, a["diff"], rng) if kind == "scattered" else structured_edit(base, a["weights"], rng)
        _, stats = tool.diff_of(w, base)
        if {k: s["changed"] for k, s in stats.items()} != {k: s["changed"] for k, s in a["diff"].items()}:
            raise SystemExit(f"call {a['call']}: the random edit has another size: {stats} vs {a['diff']}")
        want = {"kind": kind, "seed": seed, "call": a["call"], "agent_sha": a["weights_sha"],
                "weights_sha": tool.weights_sha(w), "episodes": m["episodes"]}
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
                   "edit_size": stats, "agent_edit_size": a["diff"],
                   "action_flips": flips(w), "agent_action_flips": flips(a["weights"]), "npz_sha256": sha256(npz)}
            write_json(path, rec)
        tries.append(rec)
        print(f"try for call {a['call']:03d}: random {rec['score']} (agent {a['score']})", flush=True)
    best = max(tries, key=lambda r: r["score"])
    summary = {"kind": kind, "source_sha256": m["checkpoint_sha256"], "agent_shas": [a["weights_sha"] for a in attempt],
               "tries": len(tries), "seed": seed, "dev_seed": DEV_SEED, "best_call": best["call"],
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
    p.add_argument("--kind", choices=("scattered", "structured"), required=True)
    a = p.parse_args(argv)
    run(a.manifest, a.packet, a.out, a.seed, a.kind)
    return 0
