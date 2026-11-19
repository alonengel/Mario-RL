"""Train the stage-1 DDQN baseline (the PyTorch Mario tutorial on our stack).

    python -m baseline_ddqn.train --out <dir> [--episodes N] [--max-steps-per-episode M]
        [--total-steps T] [--burnin B] [--seed S] [--device auto|cpu|cuda] [--level 1-1]
        [--fast-layers] ...           (python -m baseline_ddqn.train --help for all flags)

For the compute node (no `-m` allowed) use the wrapper script:
    python public/project/scripts/train_baseline_ddqn.py --out {out} ...

Follows the node rules (alon/compute/listener-spec-proposed.md):
- writes ONLY under --out (default: env MARIO_OUT): metrics.csv, summary.json, checkpoint_final.pt
- metrics.csv gets one row per episode, flushed as it goes; summary.json is rewritten at the end
  (also after a STOP or a crash, with "status" saying which)
- a file named STOP in the output folder ends the run cleanly (checked every --stop-check-every
  env steps and between episodes): the partial episode is logged, the checkpoint saved, exit 0
- no network, no subprocesses, no pip; the git commit comes from MARIO_COMMIT or is read from
  the .git folder as plain text
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from .agent import DDQNAgent, DDQNConfig
from .env import make_env

METRIC_COLUMNS = [
    "episode", "steps", "return", "length", "max_x", "flag_get", "epsilon",
    "mean_loss", "mean_q", "wall_time", "end_reason",
]


# --- helpers -----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    d = DDQNConfig()
    p = argparse.ArgumentParser(prog="baseline_ddqn.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"),
                   help="output folder (default: env MARIO_OUT). Everything is written here.")
    p.add_argument("--episodes", type=int, default=None,
                   help="episodes to play (default: 40 = tutorial; no limit when --total-steps is given)")
    p.add_argument("--max-steps-per-episode", type=int, default=None,
                   help="cap on agent steps per episode (a truncation; default: no cap)")
    p.add_argument("--total-steps", type=int, default=None,
                   help="stop after this many agent steps in total (default: no cap)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = cuda if available (cuda also means ROCm/HIP builds), else cpu")
    p.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1")
    p.add_argument("--fast-layers", action="store_true",
                   help="BlockConv instead of the strided convs (faster on AMD/ROCm; Alon)")
    p.add_argument("--fused-adam", action="store_true", help="torch.optim.Adam(fused=True) on GPU")
    p.add_argument("--resize-backend", choices=["torch", "cv2"], default="torch")
    # tutorial hyperparameters, all overridable
    p.add_argument("--burnin", type=int, default=d.burnin)
    p.add_argument("--learn-every", type=int, default=d.learn_every)
    p.add_argument("--sync-every", type=int, default=d.sync_every)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--buffer-size", type=int, default=d.buffer_size)
    p.add_argument("--eps-start", type=float, default=d.eps_start)
    p.add_argument("--eps-decay", type=float, default=d.eps_decay)
    p.add_argument("--eps-min", type=float, default=d.eps_min)
    # bookkeeping
    p.add_argument("--save-every", type=int, default=500_000,
                   help="also save checkpoint_step<N>.pt every N agent steps (tutorial: 5e5; 0 = off)")
    p.add_argument("--stop-check-every", type=int, default=50, help="look for <out>/STOP every N steps")
    p.add_argument("--print-every", type=int, default=1, help="print a line every N episodes")
    p.add_argument("--deterministic", action="store_true",
                   help="torch.use_deterministic_algorithms(True) (slower; for exact reruns)")
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    if a.episodes is None:
        a.episodes = 40 if a.total_steps is None else sys.maxsize
    return a


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    return torch.device(name)


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA/HIP devices
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # only this process
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def git_commit() -> dict:
    """Commit id without starting git: MARIO_COMMIT (set by the node), else read .git as text."""
    if os.environ.get("MARIO_COMMIT"):
        return {"commit": os.environ["MARIO_COMMIT"], "source": "MARIO_COMMIT"}
    try:
        for parent in Path(__file__).resolve().parents:
            git = parent / ".git"
            if git.is_file():  # worktree: "gitdir: <path>"
                git = Path(git.read_text(encoding="utf-8").split(":", 1)[1].strip())
            if not git.is_dir():
                continue
            head = (git / "HEAD").read_text(encoding="utf-8").strip()
            if not head.startswith("ref:"):
                return {"commit": head, "branch": None, "source": ".git"}
            ref = head.split(":", 1)[1].strip()
            common = git
            if (git / "commondir").is_file():
                common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
            for base in (git, common):
                if (base / ref).is_file():
                    return {"commit": (base / ref).read_text(encoding="utf-8").strip(),
                            "branch": ref.removeprefix("refs/heads/"), "source": ".git"}
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        return {"commit": line.split()[0], "branch": ref.removeprefix("refs/heads/"),
                                "source": ".git/packed-refs"}
            return {"commit": None, "branch": ref, "source": ".git"}
    except OSError:
        pass
    return {"commit": None, "source": "unavailable"}


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform(),
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "hip": getattr(torch.version, "hip", None)}
    for pkg in ("numpy", "gymnasium", "gym-super-mario-bros", "nes-py"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def device_info(device: torch.device) -> dict:
    info = {"type": device.type}
    if device.type == "cuda":
        info["name"] = torch.cuda.get_device_name(device)
        info["backend"] = f"ROCm/HIP {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    else:
        info["name"] = platform.processor() or platform.machine()
    return info



def _fmt(x, nd=6) -> str:
    return "" if x is None else f"{x:.{nd}g}"


# --- main loop ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    t_start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    seed_everything(args.seed, args.deterministic)
    device = pick_device(args.device)
    cfg = DDQNConfig(gamma=args.gamma, lr=args.lr, batch_size=args.batch_size, buffer_size=args.buffer_size,
                     burnin=args.burnin, learn_every=args.learn_every, sync_every=args.sync_every,
                     eps_start=args.eps_start, eps_decay=args.eps_decay, eps_min=args.eps_min,
                     fast_layers=args.fast_layers, fused_adam=args.fused_adam)

    env = make_env(level=args.level, seed=args.seed, resize_backend=args.resize_backend)
    state_dim = env.observation_space.shape
    agent = DDQNAgent(state_dim, env.action_space.n, cfg, device, seed=args.seed)

    run_name = f"ddqn_basic_{args.level}_s{args.seed}"
    summary = {
        "run_name": run_name,
        "algo": "ddqn (pytorch mario tutorial port)",
        "status": "running",
        "started_at": started_at,
        "config": {"agent": cfg.to_dict(),
                   "run": {k: v for k, v in vars(args).items() if k != "out"},
                   "env": {"id": f"SuperMarioBros-{args.level}-v0", "actions": [["right"], ["right", "A"]],
                           "skip": 4, "grayscale": True, "resize": 84, "stack": 4,
                           "resize_backend": args.resize_backend, "reward": "gym-super-mario-bros 9.1.0 default"}},
        "git": git_commit(),
        "job": {k: os.environ.get(k) for k in ("MARIO_JOB", "MARIO_RUN_ID") if os.environ.get(k)},
        "versions": versions(),
        "device": device_info(device),
        "output_dir": str(out),
    }
    print(f"[baseline_ddqn] {run_name}  device={summary['device']}  out={out}", flush=True)
    print(f"[baseline_ddqn] obs={state_dim} actions={env.action_space.n} "
          f"git={summary['git'].get('commit')}", flush=True)

    totals = {"episodes": 0, "steps": 0, "updates": 0, "target_syncs": 0, "flag_gets": 0,
              "best_return": None, "best_max_x": None}
    status, stop_reason = "finished", "episodes_done"
    metrics_f = open(out / "metrics.csv", "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(metrics_f, fieldnames=METRIC_COLUMNS)
    writer.writeheader()
    metrics_f.flush()

    try:
        state, info = env.reset(seed=args.seed)
        for episode in range(args.episodes):
            if episode > 0:
                state, info = env.reset()
            ep_return, ep_len, max_x, flag = 0.0, 0, int(info.get("x_pos", 0)), False
            losses, qs = [], []
            end_reason = None
            while True:
                action = agent.act(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                agent.cache(state, next_state, action, reward, terminated)
                q, loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                    qs.append(q)
                ep_return += reward
                ep_len += 1
                max_x = max(max_x, int(info.get("x_pos", 0)))
                flag = flag or bool(info.get("flag_get", False))
                state = next_state
                if args.save_every and agent.curr_step % args.save_every == 0:
                    torch.save(agent.checkpoint(), out / f"checkpoint_step{agent.curr_step}.pt")
                # episode end (tutorial: `done or info["flag_get"]`)
                if terminated:
                    end_reason = "flag" if flag else "terminated"
                elif truncated:
                    end_reason = "truncated"
                elif flag:
                    end_reason = "flag"
                elif args.max_steps_per_episode and ep_len >= args.max_steps_per_episode:
                    end_reason = "max_steps"
                elif args.total_steps and agent.curr_step >= args.total_steps:
                    end_reason, stop_reason = "total_steps", "total_steps"
                elif agent.curr_step % args.stop_check_every == 0 and stop_file.exists():
                    end_reason, status, stop_reason = "stop_file", "stopped", "stop_file"
                if end_reason:
                    break

            row = {
                "episode": episode, "steps": agent.curr_step, "return": round(ep_return, 4),
                "length": ep_len, "max_x": max_x, "flag_get": int(flag),
                "epsilon": f"{agent.exploration_rate:.6f}",
                "mean_loss": _fmt(float(np.mean(losses)) if losses else None),
                "mean_q": _fmt(float(np.mean(qs)) if qs else None),
                "wall_time": f"{time.perf_counter() - t_start:.2f}", "end_reason": end_reason,
            }
            writer.writerow(row)
            metrics_f.flush()
            totals["episodes"] += 1
            totals["flag_gets"] += int(flag)
            totals["best_return"] = max(ep_return, totals["best_return"] if totals["best_return"] is not None else -1e9)
            totals["best_max_x"] = max(max_x, totals["best_max_x"] or 0)
            if args.print_every and (episode % args.print_every == 0 or end_reason in ("stop_file", "total_steps")):
                print(f"ep {episode:4d} | steps {agent.curr_step:7d} | return {ep_return:8.2f} | len {ep_len:5d} "
                      f"| max_x {max_x:5d} | flag {int(flag)} | eps {agent.exploration_rate:.4f} "
                      f"| loss {row['mean_loss'] or '-':>9} | q {row['mean_q'] or '-':>9} "
                      f"| updates {agent.n_updates} | {row['wall_time']} s | {end_reason}", flush=True)
            if end_reason in ("stop_file", "total_steps"):
                break
            if args.total_steps and agent.curr_step >= args.total_steps:  # budget hit on an episode end
                stop_reason = "total_steps"
                break
            if stop_file.exists():  # also between episodes
                status, stop_reason = "stopped", "stop_file"
                break
    except BaseException as exc:  # record, then re-raise (non-zero exit)
        status, stop_reason = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metrics_f.close()
        env.close()
        wall = time.perf_counter() - t_start
        if status != "failed":
            torch.save(agent.checkpoint(), out / "checkpoint_final.pt")
        totals.update(steps=agent.curr_step, updates=agent.n_updates, target_syncs=agent.n_syncs,
                      final_epsilon=agent.exploration_rate, wall_time_s=round(wall, 2),
                      steps_per_s=round(agent.curr_step / wall, 1) if wall > 0 else None,
                      buffer_size=len(agent.memory))
        summary.update(status=status, stop_reason=stop_reason, totals=totals,
                       finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       files=sorted({p.name for p in out.iterdir() if p.is_file()} | {"summary.json"}))
        if device.type == "cuda":
            summary["device"]["max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"[baseline_ddqn] {status} ({stop_reason}): {totals['episodes']} episodes, "
              f"{agent.curr_step} steps, {agent.n_updates} updates, {wall:.1f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
