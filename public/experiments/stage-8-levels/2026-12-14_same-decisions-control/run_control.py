"""Second random control of weight editing (J3r): random edits that change as many DECISIONS as the agent's edit.

    python run_control.py prepare|play|table [--workers 20]

prepare  draws the edits (no games): for each of the 7 repair attempts 20 random edits of each kind, every one fitted until
         it changes the same share of decisions as the agent's final edit, on 5,000 fixed pictures:
           scattered, structured  the old random edits (random_control.py), scaled
           rule                   one unused hidden unit rewritten so that it forces the other button in a random situation
play     every network on the practice games (seed 3000) and the final games (seed 1000), 30 each. Resumable.
table    results.csv, summary.json and the verdict by the rule in README.md.
CPU only. Networks stay in runs/ (not in git)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "project" / "src"))
from weight_editing.common import (DEV_SEED, FINAL_SEED, evaluate_checkpoint, load_source, to_arrays,  # noqa: E402
                                   to_checkpoint, write_json)
from weight_editing.random_control import structured_edit  # noqa: E402

PROJECT = Path("A:/courses/reinforcement learning/project")
NETS = PROJECT / "node-networks" / "checkpoints"
OUT = PROJECT / "runs" / "weight-editing" / "2026-12-14_j3r-same-decisions"
BASE = NETS / "2026-12-09_j3-weight-editing-rebuilt" / "base" / "checkpoint_final.pt"
ATTEMPTS = {"pilot": NETS / "2026-12-09_j3-weight-editing-rebuilt" / "agent-step1",
            **{f"opus{i}": NETS / "2026-12-11_j3-c1-opus" / f"attempt{i}-a{i + 1}" / "final-agent" for i in (1, 2, 3)},
            **{f"fable{i}": NETS / "2026-12-12_j3-c1-fable" / f"attempt{i}-a{i + 4}" / "final-agent" for i in (1, 2, 3)}}
# recorded scores on the final games; the agent's networks must replay them here
RECORDED = {"base": 1104.5, "pilot": 1284.6, "opus1": 1235.6, "opus2": 1306.4, "opus3": 1287.6,
            "fable1": 1533.2, "fable2": 1312.3, "fable3": 1454.1}
KINDS, DRAWS, PICTURES, PICTURE_SEED, MAX_REDRAWS = ("scattered", "structured", "rule"), 20, 5000, 4001, 50


def arrays_of(path: Path) -> dict:
    return to_arrays(load_source(path))


def pictures() -> np.ndarray:
    """5,000 states the unedited network meets on 1-1 with 20% random buttons (as random_control, other seed, more)."""
    from baseline_ddqn.env import make_env
    from generalization.loaders import load_checkpoint

    policy, rng, pics = load_checkpoint(BASE, "cpu"), np.random.default_rng(PICTURE_SEED), []
    env = make_env("1-1")
    obs, _ = env.reset(seed=PICTURE_SEED)
    while len(pics) < PICTURES:
        pics.append(np.asarray(obs).copy())
        obs, _, term, trunc, _ = env.step(int(rng.integers(2)) if rng.random() < 0.2 else int(policy(obs)))
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    return np.stack(pics)


@torch.no_grad()
def features(pics: np.ndarray) -> torch.Tensor:
    """The output of the (locked) picture layers: all edits are in the two linear layers behind them."""
    from generalization.loaders import load_checkpoint

    net = load_checkpoint(BASE, "cpu").net.online
    x = [net[:7](torch.from_numpy(pics[i:i + 250]).float() / 255) for i in range(0, len(pics), 250)]
    return torch.cat(x)


@torch.no_grad()
def lead(w: dict, feats: torch.Tensor) -> np.ndarray:
    """Q[right+jump] - Q[right] per picture: how clear the decision is (0 = a tie)."""
    t = {k: torch.from_numpy(w[k].copy()) for k in ("7.weight", "7.bias", "9.weight", "9.bias")}
    q = torch.relu(feats @ t["7.weight"].T + t["7.bias"]) @ t["9.weight"].T + t["9.bias"]
    return (q[:, 1] - q[:, 0]).numpy()


def actions(w: dict, feats: torch.Tensor) -> np.ndarray:
    return (lead(w, feats) > 0).astype(int)   # argmax: a tie goes to button 0


def direction(base: dict, agent: dict, kind: str, rng) -> dict:
    """A random change of the agent's size: same number of changed weights and same L2 in every array."""
    if kind == "structured":
        w = structured_edit(base, agent, rng)
        return {k: w[k].astype(np.float64) - base[k] for k in base if not np.array_equal(w[k], base[k])}
    out = {}
    for k in base:
        d = agent[k].astype(np.float64) - base[k]
        n = int(np.count_nonzero(d))
        if n:
            new, idx = np.zeros(d.size), rng.choice(d.size, size=n, replace=False)
            v = rng.standard_normal(n)
            new[idx] = v * (np.linalg.norm(d) / np.linalg.norm(v))
            out[k] = new.reshape(d.shape)
    return out


def random_rule(base: dict, feats: torch.Tensor, m: np.ndarray, rng):
    """f(threshold) -> network: a unit that never fires on the pictures becomes "the screen looks like picture p: press the
    other button than now". p and the unit are random; a lower threshold makes the rule cover more pictures."""
    x = feats.numpy()
    p = int(rng.integers(len(x)))
    v = x[p] - x.mean(0)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    a = x @ v
    v, a = v / a.std(), a / a.std()
    fires = (x @ base["7.weight"].T + base["7.bias"] > 0).any(0)
    unit, side = int(rng.choice(np.flatnonzero(~fires))), -1.0 if m[p] > 0 else 1.0   # side +1: push to jump
    push = 20 * float(np.quantile(np.abs(m), 0.95))   # per standard deviation above the threshold: a clear push

    def make(threshold: float) -> dict:
        w = {k: q.copy() for k, q in base.items()}
        w["7.weight"][unit], w["7.bias"][unit] = v, -threshold
        w["9.weight"][:, unit] = (-side * push / 2, side * push / 2)
        return w
    return make, float(a.max())


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nets").mkdir(exist_ok=True)
    torch.set_num_threads(8)
    ckpt, base = load_source(BASE), arrays_of(BASE)
    feats = features(pictures())
    from generalization.loaders import load_checkpoint
    a0, m0 = actions(base, feats), np.abs(lead(base, feats))
    signed = lead(base, feats)

    def clear(w: dict) -> float:
        """Median |Q difference| of the unedited network on the pictures where w decides otherwise."""
        return round(float(np.median(m0[actions(w, feats) != a0])), 4)

    check = load_checkpoint(BASE, "cpu")
    pics = pictures()[:200]
    assert [check(p) for p in pics] == a0[:200].tolist(), "the short forward pass differs from the project's"
    print(f"pictures: {len(a0)}, unedited jumps on {a0.mean():.3f}", flush=True)
    rows = [{"net": "base", "attempt": "", "kind": "base", "changed": 0.0, "scale": 0, "clear": 0}]
    print(f"all decisions: median |Q difference| {np.median(m0):.3f}", flush=True)
    torch.save(to_checkpoint(ckpt, base, {"arm": "base"}), OUT / "nets" / "base.pt")
    for a, (name, folder) in enumerate(ATTEMPTS.items()):
        agent = arrays_of(folder / "checkpoint_final.pt")
        edited = [k for k in base if not np.array_equal(agent[k], base[k])]
        assert all(k.startswith(("7.", "9.")) for k in edited), edited
        target = float((actions(agent, feats) != a0).mean())
        torch.save(to_checkpoint(ckpt, agent, {"arm": "agent", "attempt": name}), OUT / "nets" / f"{name}_agent.pt")
        rows.append({"net": f"{name}_agent", "attempt": name, "kind": "agent", "changed": target, "scale": 1, "clear": clear(agent)})
        tol = max(1.0 / PICTURES, 0.1 * target)
        for kind_i, kind in enumerate(KINDS):
            redraws = 0
            for draw in range(DRAWS):
                for attempt in range(MAX_REDRAWS + 1):
                    rng = np.random.default_rng([a, kind_i, draw, attempt])
                    if kind == "rule":
                        make, top = random_rule(base, feats, signed, rng)
                    else:
                        d = direction(base, agent, kind, rng)

                    def at(s: float) -> tuple[float, dict]:
                        w = make(top - s) if kind == "rule" else \
                            {k: (base[k] + s * d[k]).astype(np.float32) if k in d else base[k] for k in base}
                        return float((actions(w, feats) != a0).mean()), w

                    lo, hi, best = 0.0, 2.0 ** -8, None
                    while hi <= 16 and at(hi)[0] < target:   # the first scale that changes enough decisions
                        lo, hi = hi, hi * 2
                    for _ in range(30):
                        mid = (lo + hi) / 2
                        c, w = at(mid)
                        if best is None or abs(c - target) < abs(best[0] - target):
                            best = (c, mid, w)
                        if abs(c - target) <= tol / 4:
                            break
                        lo, hi = (mid, hi) if c < target else (lo, mid)
                    if abs(best[0] - target) <= tol:
                        break
                    redraws += 1
                else:
                    sys.exit(f"{name} {kind} draw {draw}: no scale changes {target:.4f} of the decisions")
                net = f"{name}_{kind}_{draw:02d}"
                torch.save(to_checkpoint(ckpt, best[2], {"arm": "same-decisions", "attempt": name, "kind": kind, "draw": draw}),
                           OUT / "nets" / f"{net}.pt")
                rows.append({"net": net, "attempt": name, "kind": kind, "changed": best[0], "scale": best[1], "clear": clear(best[2])})
            s = [r for r in rows if r["attempt"] == name and r["kind"] == kind]
            print(f"{name:7s} {kind:10s} agent changes {target:.4f}; random {np.mean([r['changed'] for r in s]):.4f}, "
                  f"scale {np.median([r['scale'] for r in s]):.3f}, redraws {redraws}; median |Q difference| where it changes: agent {clear(agent):.3f}, "
                  f"random {np.median([r['clear'] for r in s]):.3f}", flush=True)
    write_json(OUT / "networks.json", rows)


def one(net: str, seed: int) -> str:
    out = OUT / "games" / f"{net}_seed{seed}.json"
    if not out.is_file():
        res = evaluate_checkpoint(OUT / "nets" / f"{net}.pt", seed, 30)
        write_json(out, {"net": net, "seed": seed, "max_x": [int(r["max_x"]) for r in res["rows"]],
                         "flag": [int(r["flag_get"]) for r in res["rows"]]})
    return f"{net} {seed}"


def play(workers: int) -> None:
    rows = json.loads((OUT / "networks.json").read_text(encoding="utf-8"))
    (OUT / "games").mkdir(exist_ok=True)
    rows.sort(key=lambda r: r["kind"] not in ("base", "agent"))   # the known networks first
    jobs = [(r["net"], s) for s in (FINAL_SEED, DEV_SEED) for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(one, *j) for j in jobs]
        for i, f in enumerate(as_completed(fs), 1):
            f.result()
            if i % 40 == 0 or i == len(fs):
                print(f"{i}/{len(fs)}", flush=True)


def table() -> None:
    rows = json.loads((OUT / "networks.json").read_text(encoding="utf-8"))
    for r in rows:
        for seed, col in ((DEV_SEED, "practice"), (FINAL_SEED, "final")):
            g = json.loads((OUT / "games" / f"{r['net']}_seed{seed}.json").read_text(encoding="utf-8"))
            r[col], r[col + "_flags"] = round(float(np.mean(g["max_x"])), 2), sum(g["flag"])
    by = {r["net"]: r for r in rows}
    for k, v in RECORDED.items():
        got = by["base" if k == "base" else f"{k}_agent"]["final"]
        assert abs(got - v) < 0.06, f"{k}: {got} here, {v} recorded"
    base, edits = by["base"], list(csv.DictReader(open(HERE.parent / "2026-12-13_random-edit-sizes" / "random_edits.csv")))
    label = {"pilot": "Fable pilot", **{f"opus{i}": f"Opus {i}" for i in (1, 2, 3)}, **{f"fable{i}": f"Fable a{i + 4}" for i in (1, 2, 3)}}
    rng, out = np.random.default_rng(0), []
    for name in ATTEMPTS:
        ag = by[f"{name}_agent"]
        rd = [r for r in rows if r["attempt"] == name and r["kind"] in KINDS]
        f, p = np.array([r["final"] for r in rd]), np.array([r["practice"] for r in rd])
        n = sum(e["attempt"] == label[name] and e["kind"] == "scattered" for e in edits)   # networks the agent scored
        pick = [rng.choice(len(rd), n, replace=False) for _ in range(10000)]
        best_of_n = np.array([f[i[np.argmax(p[i])]] for i in pick])
        below = {k: sum(r["final"] < ag["final"] for r in rd if r["kind"] == k) for k in KINDS}
        out.append({"attempt": name, "changed_agent": round(ag["changed"], 4), "changed_random": round(float(np.mean([r["changed"] for r in rd])), 4),
                    "agent_gain": round(ag["final"] - base["final"], 1),
                    **{f"random_gain_{k}": round(float(np.mean([r["final"] for r in rd if r["kind"] == k])) - base["final"], 1) for k in KINDS},
                    "random_gain_sd": round(float(f.std(ddof=1)), 1), "random_gain_max": round(float(f.max()) - base["final"], 1),
                    "random_below_agent": int((f < ag["final"]).sum()), "random_edits": len(rd), "passes": all(below[k] >= 18 for k in KINDS) and sum(below.values()) >= 57,
                    **{f"below_agent_{k}": below[k] for k in KINDS},
                    "tries": n, "best_of_n_gain": round(float(best_of_n.mean()) - base["final"], 1),
                    "best_of_n_reaches_agent": round(float((best_of_n >= ag["final"]).mean()), 3)})
    k = sum(o["passes"] for o in out)
    verdict = "shown" if k >= 6 else "mostly shown" if k >= 4 else "not shown"
    write_json(HERE / "summary.json", {"base_final": base["final"], "base_practice": base["practice"], "attempts": out, "passes": k, "verdict": verdict})
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for o in out:
        print(o)
    print(f"passes {k} of 7: {verdict}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("prepare", "play", "table"))
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    play(args.workers) if args.what == "play" else {"prepare": prepare, "table": table}[args.what]()
