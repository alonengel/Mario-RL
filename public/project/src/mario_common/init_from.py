"""--init-from PATH (both trainers, off by default): start a NEW run from the network of a checkpoint.

Weights only: the optimizer, counters, epsilon and replay buffer start fresh. DDQN: the checkpoint's online
network goes into online AND target. PPO: the whole policy (features, action head, value head).
A resume never loads the file again (its SHA256 is in the resume hash). Loading draws no random numbers.
Note for DDQN: epsilon starts at --eps-start (1.0) as in any new run; pass --eps-start to change that.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch


def describe(path: str | Path) -> dict:
    """For summary.json config.init_from; the SHA256 also goes into the resume hash."""
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "loaded": "network weights only; fresh optimizer"}


def _load_matching(module: torch.nn.Module, state: dict, path, flags: str) -> None:
    own = module.state_dict()
    bad = [f"missing {k}" for k in own if k not in state] + [f"unexpected {k}" for k in state if k not in own]
    bad += [f"{k}: file {tuple(state[k].shape)}, run {tuple(own[k].shape)}" for k in own
            if k in state and state[k].shape != own[k].shape]
    if bad:
        raise SystemExit(f"--init-from {path}: the network has a different architecture than this run "
                         f"(check {flags}):\n  " + "\n  ".join(bad))
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise SystemExit(f"--init-from {path}: the network contains NaN or infinity")
    module.load_state_dict(state)


def init_ddqn(net, path: str | Path) -> None:
    """net: baseline_ddqn.net.MarioNet."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = {k[len("online."):]: v for k, v in ckpt["model"].items() if k.startswith("online.")}
    except Exception as exc:  # noqa: BLE001 (any unreadable file)
        raise SystemExit(f"--init-from {path}: not a DDQN checkpoint (.pt): {exc}") from exc
    _load_matching(net.online, state, path, "--fast-layers, --dueling, --obs-type")
    net.sync_target()


def init_ppo(policy, path: str | Path) -> None:
    """policy: the SB3 model's policy."""
    from stable_baselines3.common.save_util import load_from_zip_file

    try:
        _, params, _ = load_from_zip_file(path, device="cpu", load_data=False)
        state = params["policy"]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"--init-from {path}: not a PPO checkpoint (.zip): {exc}") from exc
    _load_matching(policy, state, path, "--fast-layers, --obs-type; frozen-encoder policies cannot be used")
