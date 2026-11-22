"""Quick checks for ppo_sb3 (about a minute, a tiny run included).

    python -m ppo_sb3.selftest [--out DIR]             (from public/project/src)
    python public/project/src/ppo_sb3/selftest.py      (as a file, from the repo root)

1. extractor: TutorialCNN maps (B, 4, 84, 84) to (B, 512) and has exactly as many parameters as
   SB3's NatureCNN (same shapes, our code path).
2. fast layers: FastTutorialCNN loaded from a TutorialCNN gives the same outputs (cpu, and cuda
   if available); gradients flow through BlockConv.
3. policy wiring (as train.py builds it, on a stub env with the real spaces): no VecTransposeImage,
   heads directly on the 512 features (net_arch=[]), the uint8 obs is divided by 255 exactly once,
   and a fast-layers policy loaded from a standard one gives the same logits and values.
4. tiny training run through train.main with 2 SubprocVecEnv workers (spawn), 2 eval points:
   metrics.csv / eval.csv / progress.csv / summary.json / checkpoints exist, status "finished".
5. STOP: with <out>/STOP present the run ends at once with status "stopped" and exit code 0.
6. shaped reward (stage 3): a tiny --reward shaped run (2 envs, dummy vec env) logs BOTH returns
   per episode (default_return and shaped_return, return = shaped_return) in metrics.csv and
   eval.csv, the indicator columns, the full ShapingConfig in summary.json, run name ppo_shaped_1-1_s0.
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # run as a file: put public/project/src on the import path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import NatureCNN
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage, is_vecenv_wrapped

from mario_common import resolve_out
from ppo_sb3 import train
from ppo_sb3.fast_cnn import FastTutorialCNN, load_standard_policy
from ppo_sb3.features import TutorialCNN

SPACE = spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)


class StubEnv(gym.Env):
    """The Mario env's spaces without the emulator (for wiring checks only)."""

    observation_space = SPACE
    action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


def check_extractor() -> None:
    std = TutorialCNN(SPACE)
    n_ours = sum(p.numel() for p in std.parameters())
    n_sb3 = sum(p.numel() for p in NatureCNN(SPACE).parameters())
    y = std(torch.rand(3, 4, 84, 84))
    assert y.shape == (3, 512), y.shape
    assert n_ours == n_sb3, (n_ours, n_sb3)
    print(f"extractor  TutorialCNN out {tuple(y.shape)}, {n_ours} params (= NatureCNN {n_sb3})")


def check_fast_layers(tol: float = 1e-4) -> None:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        std = TutorialCNN(SPACE).to(dev)
        fast = FastTutorialCNN(SPACE).to(dev)
        fast.load_standard(std)
        x = torch.rand(64, 4, 84, 84, device=dev)  # what SB3 passes in: floats in [0, 1]
        with torch.no_grad():
            a, b = std(x), fast(x)
        diff = (a - b).abs().max().item()
        verdict = "same outputs" if diff < tol else "OUTPUTS DIFFER"
        print(f"fast cnn   {dev:4s} FastTutorialCNN vs TutorialCNN: {verdict}, max |diff| {diff:.1e} "
              f"(|out| up to {a.abs().max().item():.3f})")
        assert diff < tol, "fast layers are not equivalent"
        fast(x).sum().backward()
        assert fast.cnn[0].conv.weight.grad is not None and fast.cnn[2].conv.weight.grad is not None


def _stub_model(extractor) -> PPO:
    kwargs = {"features_extractor_class": extractor, "net_arch": [], "normalize_images": True,
              "share_features_extractor": True}
    return PPO("CnnPolicy", DummyVecEnv([StubEnv]), n_steps=16, batch_size=16, policy_kwargs=kwargs,
               seed=0, device="cpu", verbose=0)


def check_policy_wiring(tol: float = 1e-4) -> None:
    std_model, fast_model = _stub_model(TutorialCNN), _stub_model(FastTutorialCNN)
    pol = std_model.policy
    assert not is_vecenv_wrapped(std_model.get_env(), VecTransposeImage), "channel-first obs was transposed"
    assert std_model.observation_space.shape == (4, 84, 84)
    assert pol.action_net.in_features == 512 and pol.value_net.in_features == 512
    assert sum(p.numel() for p in pol.mlp_extractor.parameters()) == 0, "net_arch should be empty"

    obs = torch.randint(0, 256, (8, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        via_sb3 = pol.extract_features(obs, pol.features_extractor)  # SB3's preprocess + extractor
        by_hand = pol.features_extractor(obs.float() / 255.0)
    assert torch.allclose(via_sb3, by_hand, atol=1e-6), "obs not normalised exactly once"

    load_standard_policy(fast_model.policy, pol)
    with torch.no_grad():
        la = pol.get_distribution(obs).distribution.logits
        lb = fast_model.policy.get_distribution(obs).distribution.logits
        va, vb = pol.predict_values(obs), fast_model.policy.predict_values(obs)
    diff = max((la - lb).abs().max().item(), (va - vb).abs().max().item())
    print(f"policy     no transpose, heads on 512 features, /255 once; fast vs standard policy: "
          f"max |diff| {diff:.1e} (logits + values)")
    assert diff < tol, "fast-layers policy differs"


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_tiny_run(out: Path) -> None:
    run = out / "tiny_run"
    rc = train.main(["--out", str(run), "--total-steps", "256", "--n-envs", "2", "--n-steps", "64",
                     "--batch-size", "64", "--eval-every", "128", "--eval-episodes", "1",
                     "--eval-max-steps", "40", "--print-every", "1"])
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert rc == 0 and s["status"] == "finished", s["status"]
    assert s["totals"]["steps"] == 256, s["totals"]
    assert [p["train_step"] for p in s["eval"]] == [128, 256], s["eval"]
    for name in ("metrics.csv", "eval.csv", "progress.csv", "checkpoint_step128.zip", "checkpoint_final.zip"):
        assert (run / name).is_file(), name
    ev = _rows(run / "eval.csv")
    assert len(ev) == 2 and {r["train_step"] for r in ev} == {"128", "256"}, ev
    met = _rows(run / "metrics.csv")  # 256 random-ish steps on 1-1 usually finish a few episodes
    print(f"tiny run   finished: {s['totals']['steps']} steps, {len(met)} episodes logged, "
          f"eval points {[p['train_step'] for p in s['eval']]}, "
          f"{s['totals']['train_steps_per_s']} steps/s, files {s['files']}")


def check_stop(out: Path) -> None:
    run = out / "stop_run"
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").write_text("selftest\n", encoding="utf-8")
    rc = train.main(["--out", str(run), "--total-steps", "100000", "--n-envs", "2", "--n-steps", "64",
                     "--batch-size", "64", "--eval-every", "0", "--stop-check-every", "1", "--print-every", "0"])
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert rc == 0 and s["status"] == "stopped" and s["stop_reason"] == "stop_file", s["status"]
    assert s["totals"]["steps"] <= 2, s["totals"]
    assert (run / "checkpoint_final.zip").is_file()
    print(f"stop       STOP honoured after {s['totals']['steps']} steps, exit 0, checkpoint saved")


def check_shaped_run(out: Path) -> None:
    from shaping.rewards import ShapingConfig

    run = out / "shaped_run"
    rc = train.main(["--out", str(run), "--reward", "shaped", "--shaping", "stall_frames=120",
                     "--total-steps", "512", "--n-envs", "2", "--n-steps", "64", "--batch-size", "64",
                     "--vec-env", "dummy", "--eval-every", "512", "--eval-episodes", "1",
                     "--eval-max-steps", "40", "--print-every", "0", "--checkpoints", "none", "--device", "cpu"])
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert rc == 0 and s["status"] == "finished" and s["run_name"] == "ppo_shaped_1-1_s0", s["run_name"]
    assert s["config"]["reward"]["variant"] == "shaped"
    assert s["config"]["reward"]["shaping_config"] == ShapingConfig(stall_frames=120).to_dict()
    assert "run_flags" in s["hacking"]
    met, ev = _rows(run / "metrics.csv"), _rows(run / "eval.csv")
    assert met and ev, (len(met), len(ev))
    for r in met + ev:
        assert r["default_return"] != "" and r["shaped_return"] != "", r
        assert abs(float(r["return"]) - float(r["shaped_return"])) < 1e-2, r   # float32 VecMonitor sum
        assert r["stall_frac"] != "" and r["jump_frac"] != "" and r["time_left"] != "", r
    r = met[0]
    print(f"shaped     ppo --reward shaped: {len(met)} episodes + {len(ev)} eval row(s) log both returns, e.g. "
          f"return {r['return']} = shaped {r['shaped_return']}, default {r['default_return']}, max_x {r['max_x']}, "
          f"stall_frac {r['stall_frac']}, jump_frac {r['jump_frac']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"),
                   help="scratch folder (default: env MARIO_OUT, else a temp dir)")
    p.add_argument("--skip-runs", action="store_true", help="only the network checks (1-3)")
    args = p.parse_args(argv)
    check_extractor()
    check_fast_layers()
    check_policy_wiring()
    if not args.skip_runs:
        if args.out:
            out = resolve_out(args)
            check_tiny_run(out)
            check_stop(out)
            check_shaped_run(out)
        else:
            with tempfile.TemporaryDirectory(prefix="ppo_sb3_selftest_") as tmp:
                check_tiny_run(Path(tmp))
                check_stop(Path(tmp))
                check_shaped_run(Path(tmp))
    print("ppo_sb3 selftest: all OK")
    return 0


if __name__ == "__main__":  # also the spawn guard for the tiny run's worker processes
    sys.exit(main())
