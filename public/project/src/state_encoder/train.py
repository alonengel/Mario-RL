"""Train the encoders (see the package docstring); the last epoch is saved as an encoder file.

    python public/project/scripts/train_encoder.py --data <b2-data>/1-1 --out <b2-encoders>
        [--kind all|autoencoder|next|random] [--epochs 30] [--seed 0] [--device cuda] [--probe <b2-data>/1-2]

Writes <out>/<kind>.pt (the encoder file), <out>/<kind>.train.json (config, loss per epoch) and, for the
autoencoder, <out>/autoencoder.decoder.pt (next: <out>/next.predictor.pt), which only probe.py reads.
All kinds start from make_encoder(seed), so "random" is the other two before training.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mario_common.run_io import git_commit, set_seeds, utc_now, versions

from .data import Dataset
from .models import KINDS, Decoder, Encoder, Predictor, make_encoder, save_encoder_file

K = 4                    # predict 1..4 actions ahead
EMA = 0.99
VIC = (25.0, 25.0, 1.0)  # VICReg's published weights: prediction, variance, covariance


def vicreg_terms(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance (hinge: every dimension's std >= 1) and covariance (off-diagonal -> 0) terms."""
    z = z - z.mean(0)
    var = F.relu(1.0 - torch.sqrt(z.var(0) + 1e-4)).mean()
    cov = (z.T @ z) / (len(z) - 1)
    off = cov * (1 - torch.eye(len(cov), device=z.device))
    return var, off.pow(2).sum() / z.shape[1]


def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return ((pred - target).pow(2).mean(1) * valid).sum() / valid.sum().clamp(min=1)


def ae_loss(ds: Dataset, i: torch.Tensor, enc: Encoder, dec: Decoder) -> tuple[torch.Tensor, dict]:
    x = ds.stacks(i)
    loss = F.mse_loss(dec(enc(x)), x)
    return loss, {"recon_mse": loss.detach()}


def next_loss(ds: Dataset, i: torch.Tensor, enc: Encoder, target: Encoder,
              pred: Predictor) -> tuple[torch.Tensor, dict]:
    act, nxt, valid = ds.windows(i, K)
    z = enc(ds.stacks(i))
    with torch.no_grad():
        tz = target(ds.stacks(nxt.reshape(-1))).view(len(i), K, -1)
    per_k = [masked_mse(p, tz[:, k], valid[:, k]) for k, p in enumerate(pred.rollout(z, act))]
    var, cov = vicreg_terms(z)
    loss = VIC[0] * torch.stack(per_k).mean() + VIC[1] * var + VIC[2] * cov
    return loss, {**{f"pred_mse_k{k + 1}": v.detach() for k, v in enumerate(per_k)},
                  "var_term": var.detach(), "cov_term": cov.detach(), "code_std_min": z.detach().std(0).min()}


def run_epoch(ds: Dataset, idx: np.ndarray, batch: int, loss_fn, opt=None, after=None, rng=None) -> dict:
    """One pass over full batches; trains if opt is given. Mean of every logged value over the batches.

    Both passes are shuffled (the VICReg terms are batch statistics, so a batch of consecutive frames
    would not be comparable); the validation pass always in the same order.
    """
    order = (rng if opt is not None else np.random.default_rng(0)).permutation(idx)
    tot, n = {}, 0
    for s in range(0, max(len(order) - batch + 1, 1), batch):
        with torch.set_grad_enabled(opt is not None):
            loss, logs = loss_fn(torch.from_numpy(order[s:s + batch]).to(ds.device))
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            after()
        for k, v in {"loss": loss.detach(), **logs}.items():
            tot[k] = tot.get(k, 0) + v
        n += 1
    return {k: float(v) / n for k, v in tot.items()}


@torch.no_grad()
def encode_all(ds: Dataset, f, idx: np.ndarray, batch: int = 1024) -> torch.Tensor:
    return torch.cat([f(ds.stacks(b)) for b in torch.from_numpy(idx).to(ds.device).split(batch)])


def train_encoder(kind: str, ds: Dataset, out: Path, epochs: int = 30, seed: int = 0, lr: float = 3e-4,
                  batch: int = 256) -> dict:
    t0 = time.perf_counter()
    set_seeds(seed, deterministic=True)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, 0xE2C])
    enc = make_encoder(seed).to(ds.device)
    hist, extra = [], None
    if kind != "random":
        if kind == "autoencoder":
            pick = ds.obs_indices
            extra = Decoder().to(ds.device)

            def after() -> None:
                pass

            def loss_fn(i):
                return ae_loss(ds, i, enc, extra)
        else:
            pick = ds.transition_indices
            extra, target = Predictor().to(ds.device), copy.deepcopy(enc).requires_grad_(False)

            def after() -> None:
                with torch.no_grad():
                    for p, q in zip(target.parameters(), enc.parameters()):
                        p.lerp_(q, 1 - EMA)

            def loss_fn(i):
                return next_loss(ds, i, enc, target, extra)
        opt = torch.optim.Adam([*enc.parameters(), *extra.parameters()], lr=lr)
        tr, va = pick("train"), pick("val")
        for ep in range(epochs):
            t = run_epoch(ds, tr, batch, loss_fn, opt, after, rng)
            v = run_epoch(ds, va, batch, loss_fn)  # logged only: no early stopping, no selection
            hist.append({"epoch": ep + 1, "train": t, "val": v})
            print(f"[{kind}] epoch {ep + 1}/{epochs} train " + " ".join(f"{k} {x:.4g}" for k, x in t.items())
                  + " | val " + " ".join(f"{k} {x:.4g}" for k, x in v.items())
                  + f" | {time.perf_counter() - t0:.0f} s", flush=True)
    codes = encode_all(ds, enc, ds.obs_indices("train"))
    mean, std = codes.mean(0), codes.std(0).clamp(min=1e-6)
    meta = {"kind": kind, "seed": seed, "epochs": 0 if kind == "random" else epochs, "lr": lr, "batch": batch, "K": K,
            "ema": EMA, "vicreg": list(VIC), "data": str(ds.folder), "data_transitions": ds.meta["transitions"],
            "created_at": utc_now(), "git": str(git_commit().get("commit"))}
    sha = save_encoder_file(out / f"{kind}.pt", kind, enc, mean, std, meta)
    if extra is not None:
        torch.save(extra.state_dict(), out / f"{kind}.{'decoder' if kind == 'autoencoder' else 'predictor'}.pt")
    rec = {**meta, "sha256": sha, "seconds": round(time.perf_counter() - t0, 1), "versions": versions(), "history": hist}
    (out / f"{kind}.train.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"[{kind}] saved {out / f'{kind}.pt'} sha256 {sha} in {rec['seconds']} s", flush=True)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=(*KINDS, "all"), default="all")
    p.add_argument("--data", required=True, help="the 1-1 dataset folder (collect_encoder_data.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--probe", metavar="DATA12", default=None,
                   help="afterwards run probe.py on every encoder in --out (value: the 1-2 dataset folder)")
    p.add_argument("--probe-only", action="store_true", help="with --probe: do not train")
    a = p.parse_args(argv)
    ds = Dataset(a.data, a.device)
    if {s["level"] for s in ds.meta["streams"]} != {"1-1"}:
        p.error("encoders train on 1-1 only")
    if not a.probe_only:
        for kind in KINDS if a.kind == "all" else (a.kind,):
            train_encoder(kind, ds, Path(a.out), a.epochs, a.seed)
    if a.probe:
        from .probe import probe_folder

        probe_folder(Path(a.out), ds, Dataset(a.probe, a.device), a.epochs, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
