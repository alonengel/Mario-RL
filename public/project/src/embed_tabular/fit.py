"""B5 preparation, outside the 1M-step training budget (declared, as B2 did):

    collect  play 1-1 and save every observed frame + the RAM features (x, y, vertical state, y speed)
             policy random, or b4:<eps> (B4's fine table, so the data reaches the end of the level)
    fsq      train our FSQ encoder-decoder on the collected frames (GPU)
    dino     DINOv2-S CLS features of every frame -> PCA 32 -> three k-means codebooks (GPU)
    probe    how much Mario's state each front-end keeps: per-id mean predictor of y, y speed, airborne
             and x on held-out frames (R^2), ids used, unseen-id rate. B4's fine RAM cells as reference.

    python public/project/scripts/embed_tabular_fit.py collect --out <dir>/c0.npz --policy b4:0.2 --steps 40000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

B4_TABLE = r"A:\courses\reinforcement learning\project\runs\stage-7-innovation\b4\b4_fine_s0\table_final.npz"


# --- collect ---------------------------------------------------------------------------------------------
def collect(out: str, policy: str, steps: int, seed: int) -> None:
    from baseline_ddqn.env import make_env
    from cell_solver.cells import FALLBACK, cell_key, features
    from cell_solver.train import CellPolicy, load_tables

    rng = np.random.default_rng(seed)
    env = make_env(level="1-1")
    n_act = int(env.action_space.n)
    b4 = None
    if policy.startswith("b4"):
        eps = float(policy.split(":")[1])
        b4 = CellPolicy(FALLBACK["fine"], load_tables(Path(os.environ.get("MARIO_B4_TABLE", B4_TABLE)), FALLBACK["fine"]))
        b4.env = env
    frames = np.zeros((steps, 84, 84), np.uint8)
    cols = {k: np.zeros(steps, np.int32) for k in ("first", "action", "x", "y", "vertical", "yvel", "next_ok")}
    b4key = np.zeros(steps, np.int64)
    i, t0 = 0, time.time()
    while i < steps:
        obs, info = env.reset()
        for _ in range(int(rng.integers(0, 31))):            # mixed starts, like the evaluator
            obs, _, term, trunc, info = env.step(int(rng.integers(n_act)))
            if term or trunc:
                obs, info = env.reset()
        first = True
        while i < steps:
            ram = env.unwrapped.ram
            f = features(ram)
            frames[i] = np.asarray(obs)[-1]
            cols["first"][i], cols["x"][i], cols["y"][i] = first, f.x, f.y
            cols["vertical"][i] = f.vertical
            cols["yvel"][i] = int(ram[0x9F]) - 256 if ram[0x9F] > 127 else int(ram[0x9F])
            b4key[i] = cell_key(f, "fine")
            if b4 is None or rng.random() < eps:
                a = int(rng.integers(n_act))
            else:
                a = b4()
            cols["action"][i] = a
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc or info["flag_get"]
            cols["next_ok"][i] = not done
            i, first = i + 1, False
            if done:
                break
    np.savez_compressed(out, frames=frames, b4key=b4key, **cols)
    print(f"collect {policy}: {steps} frames in {time.time() - t0:.0f} s, x max {cols['x'].max()} -> {out}")


def load_data(paths) -> dict:
    parts = [dict(np.load(p)) for p in paths]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    ends = np.cumsum([len(p["frames"]) for p in parts])
    d["next_ok"][ends - 1] = 0                                  # no pair across files
    d["first"][np.concatenate([[0], ends[:-1]])] = 1
    held = np.zeros(len(d["frames"]), bool)                     # last 20% of every file is held out
    for s, e in zip(np.concatenate([[0], ends[:-1]]), ends):
        held[s + int(0.8 * (e - s)):e] = True
    d["held"] = held
    return d


def pairs(d: dict, idx: np.ndarray) -> np.ndarray:
    prev = np.where(d["first"][idx] == 1, idx, idx - 1)
    return np.stack([d["frames"][prev], d["frames"][idx]], axis=1)


# --- fsq -------------------------------------------------------------------------------------------------
def fit_fsq(data, levels, out: str, epochs: int, device: str) -> None:
    import torch

    from .fsq import FSQAutoencoder

    torch.manual_seed(0)
    d = load_data(data)
    train = np.flatnonzero(~d["held"])
    model = FSQAutoencoder(levels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(train)
        tot = 0.0
        for b in range(0, len(train) - 255, 256):
            idx = train[b:b + 256]
            x = torch.from_numpy(pairs(d, idx)).to(device).float() / 255
            nxt_ok = torch.from_numpy(d["next_ok"][idx] == 1).to(device)
            tgt_next = torch.from_numpy(d["frames"][np.minimum(idx + 1, len(d["frames"]) - 1)]).to(device).float()[:, None] / 255
            a = torch.from_numpy(d["action"][idx].astype(np.int64)).to(device)
            redraw, pred, codes = model(x, a)
            loss = ((redraw - x[:, 1:]) ** 2).mean()
            if nxt_ok.any():
                loss = loss + ((pred - tgt_next) ** 2).mean(dim=(1, 2, 3))[nxt_ok].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            last_codes = codes
        print(f"fsq {levels} epoch {ep + 1}/{epochs} loss {tot / max(len(train) // 256, 1):.5f} | distinct codes in last batch "
              f"{len(torch.unique(last_codes, dim=0))}/256 ({time.time() - t0:.0f} s)",
              flush=True)
    torch.save({"levels": list(levels), "state_dict": model.state_dict(), "data": [str(p) for p in data],
                "epochs": epochs}, out)


# --- dino ------------------------------------------------------------------------------------------------
def fit_dino(data, ks, out: str, device: str) -> None:
    import torch

    from .frontends import dino_cls, load_dino

    d = load_data(data)
    model = load_dino(device)
    t0 = time.time()
    feats = torch.cat([dino_cls(model, d["frames"][b:b + 128], device) for b in range(0, len(d["frames"]), 128)])
    print(f"dino: {len(feats)} frames embedded in {time.time() - t0:.0f} s", flush=True)
    n = len(feats)
    idx = np.arange(n)
    prev = torch.from_numpy(np.where(d["first"] == 1, idx, idx - 1)).to(device)
    x = torch.cat([feats[prev], feats], dim=1)                   # (N, 768): previous + current frame
    tr = torch.from_numpy(~d["held"]).to(device)
    mean = x[tr].mean(0)
    _, _, v = torch.pca_lowrank(x[tr] - mean, q=32, center=False)
    z = (x - mean) @ v
    save = {"pca_mean": mean.cpu().numpy(), "pca_proj": v.cpu().numpy()}
    g = torch.Generator(device="cpu").manual_seed(0)
    for i, k in enumerate(ks):
        zt = z[tr]
        c = zt[torch.randperm(len(zt), generator=g)[:2 ** k].to(device)].clone()
        for _ in range(25):
            lab = torch.cat([torch.cdist(zt[b:b + 8192], c).argmin(1) for b in range(0, len(zt), 8192)])
            s = torch.zeros_like(c).index_add_(0, lab, zt)
            cnt = torch.bincount(lab, minlength=len(c)).float()[:, None]
            c = torch.where(cnt > 0, s / cnt.clamp(min=1), c)
        save[f"centres_{i}"] = c.cpu().numpy()
        print(f"dino k-means 2^{k}: {int((cnt > 0).sum())} used centres", flush=True)
    np.savez(out, **save)


# --- code ------------------------------------------------------------------------------------------------
def fit_code(encoder: str, dataset: str, ks, out: str, device: str) -> None:
    """Codebooks for our compression model, on the training split of the encoder's own dataset (state_encoder.data)."""
    import torch

    from state_encoder.data import Dataset
    from state_encoder.models import FrozenCode, load_encoder_file

    blob = load_encoder_file(encoder)
    code = FrozenCode().to(device).eval()
    code.load(blob)
    data = Dataset(dataset, device)
    idx = torch.as_tensor(data.obs_indices("train"), device=device)
    z = torch.cat([code(data.stacks(idx[b:b + 512])) for b in range(0, len(idx), 512)])
    g, books = torch.Generator(device="cpu").manual_seed(0), []
    for k in ks:
        c = z[torch.randperm(len(z), generator=g)[:2 ** k].to(device)].clone()
        for _ in range(25):
            lab = torch.cat([torch.cdist(z[b:b + 8192], c).argmin(1) for b in range(0, len(z), 8192)])
            s = torch.zeros_like(c).index_add_(0, lab, z)
            cnt = torch.bincount(lab, minlength=len(c)).float()[:, None]
            c = torch.where(cnt > 0, s / cnt.clamp(min=1), c)
        books.append(c.cpu())
        print(f"code k-means 2^{k}: {int((cnt > 0).sum())} used centres of {len(z)} frames", flush=True)
    torch.save({"encoder": {k: blob[k] for k in ("state_dict", "code_mean", "code_std")}, "centres": books}, out)


# --- probe -----------------------------------------------------------------------------------------------
def r2_by_id(ids_tr, y_tr, ids_te, y_te) -> tuple[float, float]:
    """R^2 of 'the mean of the training frames with the same id' on held-out frames; unseen -> overall mean."""
    order = np.argsort(ids_tr)
    u, start = np.unique(ids_tr[order], return_index=True)
    sums = np.add.reduceat(y_tr[order].astype(float), start)
    means = sums / np.diff(np.append(start, len(order)))
    pos = np.searchsorted(u, ids_te)
    pos = np.minimum(pos, len(u) - 1)
    seen = u[pos] == ids_te
    pred = np.where(seen, means[pos], y_tr.mean())
    ss = ((y_te - y_te.mean()) ** 2).sum()
    return float(1 - ((y_te - pred) ** 2).sum() / ss) if ss else float("nan"), float(1 - seen.mean())


def probe(data, specs, out: str, device: str) -> None:
    from .frontends import make_frontend

    d = load_data(data)
    n = len(d["frames"])
    held = d["held"]
    targets = {"y": d["y"], "yvel": d["yvel"], "airborne": (d["vertical"] > 0).astype(float), "x": d["x"]}
    report = {}

    def score(name, ids):
        row = {"ids_train": int(len(np.unique(ids[~held]))), "ids_all": int(len(np.unique(ids)))}
        for k, y in targets.items():
            r2, unseen = r2_by_id(ids[~held], y[~held], ids[held], y[held])
            row[f"r2_{k}"] = round(r2, 4)
        row["unseen_rate_heldout"] = round(unseen, 4)
        report[name] = row
        print(name, row, flush=True)

    score("b4_fine_ram (reference)", d["b4key"])
    for spec in specs:
        fe = make_frontend(spec, device)
        t0 = time.time()
        ids = np.zeros(n, np.int64)
        if spec.startswith("downscale"):
            for b in range(n):
                ids[b] = fe.keys(pairs(d, np.array([b]))[0])[0]
        elif spec.startswith("fsq"):
            for b in range(0, n, 1024):
                c = fe.codes(pairs(d, np.arange(b, min(b + 1024, n))))
                ids[b:b + len(c)] = [fe.keys_from_codes(ci)[0] for ci in c]
        else:
            import torch
            feats = torch.cat([fe.embed_frames(d["frames"][b:b + 128]) for b in range(0, n, 128)])
            idx = np.arange(n)
            prev = torch.from_numpy(np.where(d["first"] == 1, idx, idx - 1)).to(device)
            z = fe.reduce(torch.cat([feats[prev], feats], dim=1))
            ids = np.concatenate([fe.assign(z[b:b + 8192])[:, 0] for b in range(0, n, 8192)]).astype(np.int64)
        print(f"{fe.name}: ids for {n} frames in {time.time() - t0:.0f} s", flush=True)
        score(fe.name, ids)
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="embed_tabular.fit", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--policy", default="random")
    c.add_argument("--steps", type=int, default=40000)
    c.add_argument("--seed", type=int, default=0)
    for name in ("fsq", "dino", "probe"):
        s = sub.add_parser(name)
        s.add_argument("--data", nargs="+", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--device", default="cuda")
        if name == "fsq":
            s.add_argument("--levels", required=True)
            s.add_argument("--epochs", type=int, default=15)
        if name == "dino":
            s.add_argument("--k", default="14,10,6")
        if name == "probe":
            s.add_argument("--frontend", nargs="+", required=True)
    s = sub.add_parser("code")
    s.add_argument("--encoder", required=True)
    s.add_argument("--data", required=True, help="the encoder's 1-1 dataset folder")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--k", default="12,8,4")
    a = p.parse_args(argv)
    if a.cmd == "collect":
        collect(a.out, a.policy, a.steps, a.seed)
    elif a.cmd == "fsq":
        fit_fsq(a.data, [int(v) for v in a.levels.split(",")], a.out, a.epochs, a.device)
    elif a.cmd == "dino":
        fit_dino(a.data, [int(v) for v in a.k.split(",")], a.out, a.device)
    elif a.cmd == "code":
        fit_code(a.encoder, a.data, [int(v) for v in a.k.split(",")], a.out, a.device)
    else:
        probe(a.data, a.frontend, a.out, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
