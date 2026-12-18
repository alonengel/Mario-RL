"""Step A of the separate goals: can a finished agent's features predict "dead within k decisions", the distance and the score still to come?

    python public/project/scripts/predict_goals.py --actions complex12 --networks <run>/checkpoint_final.pt ... --out <folder>

Nothing is trained but small heads on the FROZEN convolutions of a finished map DDQN. Games: the test protocol (random start 0-30, 5% random
presses) with other seeds than the team's tests. Fit: 1-1. Scored: other games of 1-1, and the 7 new levels. The emulator is deterministic, so
what the head predicted for a moment is compared with what then really happened in that game.
Yardstick: the same question answered from Mario's position in the level alone, learned from the same games.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported
    action_set.take_flag(sys.argv)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

KS = (4, 8, 16, 32)
NEW = ("2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1")


def play(net, level: str, seeds) -> list[dict]:
    from baseline_ddqn.goals import PartsMeter
    from shaping.rewards import make_shaped_env

    env, games = make_shaped_env(level, "default", obs_type="grid"), []
    n = env.action_space.n
    for seed in seeds:
        rng = np.random.default_rng([seed, 77])
        obs, info = env.reset()
        meter = PartsMeter()
        meter.begin(info)
        g = {"maps": [], "x": [], "score": [], "seed": seed, "died": False, "flag": False}
        start = int(rng.integers(31))
        for step in range(2000 + start):
            if step >= start:
                g["maps"].append(np.asarray(obs).copy())
                g["x"].append(int(info["x_pos"]))
            if step < start or rng.random() < 0.05:
                a = int(rng.integers(n))
            else:
                with torch.no_grad():
                    a = int(net(torch.from_numpy(np.asarray(obs, np.uint8))[None]).argmax(1))
            obs, _, term, trunc, info = env.step(a)
            parts, dead = meter.step(info)
            if step >= start:
                g["score"].append(parts[2])
            g["died"] |= dead
            g["flag"] |= bool(info["flag_get"])
            if term or trunc or g["flag"]:
                break
        if g["maps"]:
            g["end_x"] = max(max(g["x"]), int(info["x_pos"]))
            games.append(g)
    env.close()
    return games


def table(games: list[dict]) -> dict:
    """One row per decision, with what really happened afterwards."""
    out = {"maps": np.concatenate([np.stack(g["maps"]) for g in games]), "x": np.concatenate([g["x"] for g in games]).astype(np.float64),
           "game": np.concatenate([[i] * len(g["x"]) for i, g in enumerate(games)])}
    left = np.concatenate([np.arange(len(g["x"]), 0, -1) for g in games])      # decisions until the game ends, this one included
    died = np.concatenate([[g["died"]] * len(g["x"]) for g in games])
    for k in KS:
        out[f"dead_{k}"] = (died & (left <= k)).astype(np.float64)
    out["distance"] = np.concatenate([g["end_x"] - np.maximum.accumulate(g["x"]) for g in games]).astype(np.float64)
    out["score"] = np.concatenate([np.cumsum(g["score"][::-1])[::-1] for g in games])
    return out


def auc(y, p) -> float:
    """Chance that a moment before a death gets a higher number than a safe one."""
    y = np.asarray(y) > 0.5
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(p, kind="stable")
    ranks, sp = np.empty(len(p)), np.asarray(p)[order]
    ranks[order] = np.arange(1, len(p) + 1)
    _, inv, cnt = np.unique(sp, return_inverse=True, return_counts=True)
    ranks[order] = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def explained(y, p) -> float:
    return float(1 - ((y - p) ** 2).mean() / ((y - y.mean()) ** 2).mean()) if np.var(y) > 0 else float("nan")


def features(net, maps) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([net.online[:-1](torch.from_numpy(maps[i:i + 512])) for i in range(0, len(maps), 512)])


def fit(x, y, val, yes_no: bool, seed: int):
    """A small head, 512 hidden units; stops when the held-out games get worse."""
    torch.manual_seed(seed)
    mean, sd = (0.0, 1.0) if yes_no else (float(y[~val].mean()), float(y[~val].std()) + 1e-6)
    t = torch.tensor((y - mean) / sd, dtype=torch.float32)
    head = nn.Sequential(nn.Linear(x.shape[1], 512), nn.ReLU(), nn.Linear(512, 1))
    opt = torch.optim.Adam(head.parameters(), lr=2.5e-4, weight_decay=1e-5)
    loss = nn.BCEWithLogitsLoss() if yes_no else nn.SmoothL1Loss()
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    best, keep, bad, rng = np.inf, None, 0, np.random.default_rng(seed)
    for _ in range(40):
        rng.shuffle(tr)
        for i in range(0, len(tr), 256):
            b = torch.from_numpy(tr[i:i + 256])
            opt.zero_grad()
            loss(head(x[b]).squeeze(1), t[b]).backward()
            opt.step()
        with torch.no_grad():
            v = float(loss(head(x[va]).squeeze(1), t[va]))
        if v < best - 1e-5:
            best, keep, bad = v, [p.detach().clone() for p in head.parameters()], 0
        else:
            bad += 1
            if bad == 4:
                break
    with torch.no_grad():
        for p, q in zip(head.parameters(), keep):
            p.copy_(q)

    def predict(z):
        with torch.no_grad():
            o = head(z).squeeze(1)
            return (torch.sigmoid(o) if yes_no else o * sd + mean).numpy().astype(np.float64)
    return predict


def by_position(x, y):
    """The yardstick: the average of y in each 32-pixel stretch of 1-1, shrunk to the overall average."""
    bins, m = (np.asarray(x) // 32).astype(int).clip(0, 120), y.mean()
    s, n = np.bincount(bins, y, 121), np.bincount(bins, minlength=121)
    tab = (s + 5 * m) / (n + 5)
    return lambda z: tab[(np.asarray(z) // 32).astype(int).clip(0, 120)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit-games", type=int, default=90)
    p.add_argument("--test-games", type=int, default=30)
    a = p.parse_args()
    from baseline_ddqn.net import MarioNet

    torch.set_num_threads(4)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in a.networks:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = MarioNet(tuple(ck["state_dim"]), ck["n_actions"], dueling=True)
        net.load_state_dict(ck["model"])
        net.eval()
        name = path.parent.name
        fit_games = play(net, "1-1", range(50_000, 50_000 + a.fit_games))
        data = table(fit_games)
        val = data["game"] % 5 == 0
        fx = features(net, data["maps"])
        heads = {}
        for q in [f"dead_{k}" for k in KS] + ["distance", "score"]:
            heads[q] = (fit(fx, data[q], val, q.startswith("dead"), 0), by_position(data["x"], data[q]))
        print(f"{name}: fitted on {len(fit_games)} games, {len(val)} decisions, {sum(g['died'] for g in fit_games)} deaths", flush=True)
        for lv in ("1-1", *NEW):
            games = play(net, lv, range(60_000, 60_000 + a.test_games))
            t = table(games)
            z = features(net, t["maps"])
            for q, (head, pos) in heads.items():
                score = auc if q.startswith("dead") else explained
                rows.append({"network": name, "level": lv, "question": q, "measure": "auc" if q.startswith("dead") else "explained",
                             "head": round(score(t[q], head(z)), 4), "position_only": round(score(t[q], pos(t["x"])), 4),
                             "games": len(games), "deaths": sum(g["died"] for g in games), "decisions": len(t["x"]), "share_yes": round(float(np.mean(t[q])), 4)})
            print(lv, {r["question"]: (r["head"], r["position_only"]) for r in rows[-len(heads):]}, flush=True)
    with open(a.out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (a.out / "config.json").write_text(json.dumps({"networks": [str(n) for n in a.networks], "fit_games": a.fit_games, "test_games": a.test_games}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
