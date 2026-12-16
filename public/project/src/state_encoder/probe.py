"""What each code kept (measurement only; nothing here feeds back into an encoder or a PPO run).

For every encoder, always on the standardised code, fitted on the 1-1 training episodes and measured on the
1-1 validation episodes and on 1-2 (random play, a level no encoder was trained on):
- collapse: std of every raw code dimension, and the effective rank exp(entropy of the covariance
  eigenvalue shares), 1..32, of the raw and of the standardised code
- prediction: a fresh Predictor per encoder (same size, epochs and loss, on the frozen code), so the three
  codes are compared with the same predictor. Error = mean squared error per dimension k actions ahead,
  next to the trivial predictors "copy" (next code = current code) and "mean" (the 1-1 training mean),
  and to the same predictor fed flipped actions (does the action matter?). Standardised units: on 1-1
  "mean" is about 1. A low error is easy for a code that keeps little (or only slow things), so read it
  together with the rank and the linear probes.
- reconstruction: pixel MSE of the stack ([0, 1] scale) from the code: the autoencoder's own decoder; for
  the other two a Decoder of the same size and budget fitted on the frozen code. Trivial: the mean
  1-1 training image.
- linear probes (least squares + small ridge; logistic for airborne): R2 of Mario's x in the level, x on
  the screen, y, x and y speed; balanced accuracy and AUC of "airborne". On 1-2 the 1-1 probe is applied
  as is; level x is left out there (it belongs to another map).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mario_common.run_io import set_seeds

from .data import Dataset
from .models import KINDS, Decoder, FrozenCode, Predictor, load_encoder_file
from .train import K, encode_all, masked_mse

REG_TARGETS = ("x", "screen_x", "y", "xvel", "yvel")


def effective_rank(z: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(torch.cov(z.double().T).cpu()).clamp(min=0)
    p = ev / ev.sum()
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-30))).sum()))


def fit(ds: Dataset, net, idx: np.ndarray, loss_fn, epochs: int, seed: int, batch: int = 256):
    rng = np.random.default_rng([seed, 0xF17])
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    for _ in range(epochs):
        for b in torch.from_numpy(rng.permutation(idx)).to(ds.device).split(batch):
            loss = loss_fn(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net


def fit_predictor(ds: Dataset, z: torch.Tensor, epochs: int, seed: int) -> Predictor:
    set_seeds(seed, True)
    pred = Predictor().to(ds.device)

    def loss_fn(b):
        act, nxt, valid = ds.windows(b, K)
        return torch.stack([masked_mse(p, z[nxt[:, k]], valid[:, k])
                            for k, p in enumerate(pred.rollout(z[b], act))]).mean()

    return fit(ds, pred, ds.transition_indices("train"), loss_fn, epochs, seed)


def fit_decoder(ds: Dataset, z: torch.Tensor, epochs: int, seed: int) -> Decoder:
    set_seeds(seed, True)
    dec = Decoder().to(ds.device)
    return fit(ds, dec, ds.obs_indices("train"), lambda b: F.mse_loss(dec(z[b]), ds.stacks(b)), epochs, seed)


@torch.no_grad()
def prediction_errors(ds: Dataset, z: torch.Tensor, pred: Predictor, split: str) -> dict:
    i = torch.from_numpy(ds.transition_indices(split)).to(ds.device)
    act, nxt, valid = ds.windows(i, K)
    # "flipped": always a wrong action, half the button list away (with 2 buttons: the other one, 1 - act)
    model, flipped = pred.rollout(z[i], act), pred.rollout(z[i], (act + pred.n_actions // 2) % pred.n_actions)
    out = {}
    for k in range(K):
        t, v = z[nxt[:, k]], valid[:, k]
        out[f"k{k + 1}"] = {"model": float(masked_mse(model[k], t, v)), "copy": float(masked_mse(z[i], t, v)),
                            "mean": float(masked_mse(torch.zeros_like(t), t, v)),
                            "mean_of_this_set": float(masked_mse(t[v].mean(0).expand_as(t), t, v)),
                            "model_flipped_actions": float(masked_mse(flipped[k], t, v))}
    return out


@torch.no_grad()
def recon_mse(ds: Dataset, split: str, f) -> float:
    """Mean over observations of the pixel MSE of f(indices) against the stack."""
    i = torch.from_numpy(ds.obs_indices(split)).to(ds.device)
    return sum(float((f(b) - ds.stacks(b)).pow(2).mean((1, 2, 3)).sum()) for b in i.split(512)) / len(i)


@torch.no_grad()
def mean_stack(ds: Dataset) -> torch.Tensor:
    i = torch.from_numpy(ds.obs_indices("train")).to(ds.device)
    return sum(ds.stacks(b).double().sum(0) for b in i.split(512)).div(len(i)).float()


def auc(score: np.ndarray, y: np.ndarray) -> float:
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]  # ties: mean rank
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class LinearProbes:
    """Linear read-outs fitted on (codes, RAM values) of the 1-1 training observations."""

    def __init__(self, z: np.ndarray, fields: dict[str, np.ndarray]) -> None:
        x = np.hstack([z, np.ones((len(z), 1))]).astype(np.float64)
        reg = 1e-3 * np.eye(x.shape[1])
        reg[-1, -1] = 0
        self.w = {k: np.linalg.solve(x.T @ x + reg, x.T @ fields[k].astype(np.float64)) for k in REG_TARGETS}
        # airborne: class-balanced logistic regression, Newton's method
        y = fields["airborne"].astype(np.float64)
        sw = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
        self.w_air = np.zeros(x.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(x @ self.w_air, -30, 30)))
            h = (x * (sw * p * (1 - p))[:, None]).T @ x + 1e-2 * np.eye(x.shape[1])
            step = np.linalg.solve(h, x.T @ (sw * (p - y)) + 1e-2 * self.w_air)
            self.w_air -= step
            if np.abs(step).max() < 1e-8:
                break

    def score(self, z: np.ndarray, fields: dict[str, np.ndarray], level_x: bool = True) -> dict:
        x = np.hstack([z, np.ones((len(z), 1))]).astype(np.float64)
        out = {}
        for k in REG_TARGETS:
            if k == "x" and not level_x:
                continue
            y = fields[k].astype(np.float64)
            e = x @ self.w[k] - y
            out[k] = {"r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "mae": float(np.abs(e).mean()),
                      "std_of_target": float(y.std())}
        y, s = fields["airborne"].astype(int), x @ self.w_air
        out["airborne"] = {"balanced_accuracy": float(((s > 0)[y == 1].mean() + (s <= 0)[y == 0].mean()) / 2),
                           "auc": auc(s, y), "share_airborne": float(y.mean())}
        return out


def probe_encoder(path: Path, d11: Dataset, d12: Dataset, epochs: int, seed: int, mean_img: torch.Tensor) -> dict:
    blob = load_encoder_file(path)
    code = FrozenCode().to(d11.device)
    code.load(blob)
    z11, z12 = encode_all(d11, code, d11.obs_indices("all")), encode_all(d12, code, d12.obs_indices("all"))
    tr, va = d11.obs_indices("train"), d11.obs_indices("val")
    z_val = z11[torch.from_numpy(va).to(d11.device)]

    res = {"kind": blob["kind"], "collapse": {}}
    for name, z in (("1-1 val", z_val), ("1-2", z12)):
        std = z.std(0)
        res["collapse"][name] = {
            "raw_std_min_median_max": [float(f(std * code.code_std)) for f in (torch.min, torch.median, torch.max)],
            "standardised_std_min_median_max": [float(f(std)) for f in (torch.min, torch.median, torch.max)],
            "effective_rank_raw": effective_rank(z * code.code_std), "effective_rank_standardised": effective_rank(z),
            "standardised_abs_max": float(z.abs().max())}
    res["collapse"]["1-1 val"]["raw_std"] = [round(float(v), 5) for v in z_val.std(0) * code.code_std]

    pred = fit_predictor(d11, z11, epochs, seed)
    res["prediction"] = {"1-1 val": prediction_errors(d11, z11, pred, "val"),
                         "1-2": prediction_errors(d12, z12, pred, "all")}

    if blob["kind"] == "autoencoder":
        dec = Decoder().to(d11.device)
        dec.load_state_dict(torch.load(path.with_name("autoencoder.decoder.pt"), weights_only=True))
        s11, s12 = (z * code.code_std + code.code_mean for z in (z11, z12))  # its own decoder reads the raw code
    else:
        dec, s11, s12 = fit_decoder(d11, z11, epochs, seed), z11, z12
    res["reconstruction_mse"] = {
        name: {"model": recon_mse(ds, split, lambda b, s=s: dec(s[b])),
               "mean_image": recon_mse(ds, split, lambda b: mean_img.expand(len(b), -1, -1, -1))}
        for name, ds, split, s in (("1-1 val", d11, "val", s11), ("1-2", d12, "all", s12))}

    def fields(ds: Dataset, j) -> dict:
        return {k: ds.index[k][j] for k in (*REG_TARGETS, "airborne")}

    n11 = z11.cpu().numpy()
    lp = LinearProbes(n11[tr], fields(d11, tr))
    res["linear_probes"] = {"1-1 val": lp.score(n11[va], fields(d11, va)),
                            "1-2": lp.score(z12.cpu().numpy(), fields(d12, slice(None)), level_x=False)}
    return res


def probe_folder(out: Path, d11: Dataset, d12: Dataset, epochs: int = 30, seed: int = 0) -> dict:
    mean_img = mean_stack(d11)
    res = {}
    for kind in KINDS:
        if (out / f"{kind}.pt").exists():
            res[kind] = probe_encoder(out / f"{kind}.pt", d11, d12, epochs, seed, mean_img)
            print(f"[probe] {kind}: {json.dumps(res[kind])}", flush=True)
    (out / "probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
