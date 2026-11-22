"""Quick checks for the stage-4 evaluator (about a minute on CPU, no training worth the name).

    python public/project/src/generalization/selfcheck.py [--out DIR]   (as a file, e.g. a listener job)
    python -m generalization.selfcheck                                   (from public/project/src)

1. levels: 1-1 and 1-2 build through baseline_ddqn.env.make_env with the same (4, 84, 84) uint8
   observation; prints how dark each first frame is (1-2 is underground: black background).
2. DDQN loader: a freshly initialised DDQNAgent (standard and --fast-layers) saved with
   DDQNAgent.checkpoint() loads back with the right variant and gives the same greedy actions
   as the agent itself.
3. PPO loader: a 1-iteration SB3 PPO (n_steps 16, DummyVecEnv, the train.py policy layout) saved
   as .zip loads back; the deterministic policy equals model.predict(deterministic=True); seeded
   sampling is reproducible for the same seed and episode and changes with the episode.
4. CLI: evaluate_levels.main on both checkpoints, levels 1-1 and 1-2, 1 short episode each,
   --ppo-mode both, --reference random -> 8 CSV rows, 8 results, a gap row per (label, mode),
   status "finished"; the same call again gives identical rows; a STOP file -> status "stopped"
   and no new rows.
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # run as a file: put public/project/src on the import path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

SHORT = 40  # agent steps per evaluation episode


def check_levels() -> dict:
    from baseline_ddqn.env import make_env

    out = {}
    for level in ("1-1", "1-2"):
        env = make_env(level=level)
        obs, info = env.reset(seed=0)
        assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8, (level, obs.shape, obs.dtype)
        assert (info.get("world"), info.get("stage")) == tuple(int(s) for s in level.split("-")), info
        out[level] = {"gray_mean": round(float(obs[-1].mean()), 1),
                      "share_below_40": round(float((obs[-1] < 40).mean()), 3)}
        env.close()
    assert out["1-2"]["gray_mean"] < out["1-1"]["gray_mean"], out  # underground = dark
    return out


def _obs_batch(n: int = 6) -> list[np.ndarray]:
    from baseline_ddqn.env import make_env

    env = make_env(level="1-1")
    obs, _ = env.reset(seed=0)
    batch = [obs]
    for i in range(n - 1):
        obs, *_ = env.step(i % 2)
        batch.append(obs)
    env.close()
    return batch


def make_ddqn_checkpoint(folder: Path, fast_layers: bool) -> Path:
    from baseline_ddqn.agent import DDQNAgent, DDQNConfig

    agent = DDQNAgent((4, 84, 84), 2, DDQNConfig(buffer_size=64, fast_layers=fast_layers),
                      torch.device("cpu"), seed=0)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checkpoint_final.pt"
    torch.save(agent.checkpoint(), path)
    return path, agent


def check_ddqn(tmp: Path) -> dict:
    from generalization.loaders import load_checkpoint

    batch = _obs_batch()
    res = {}
    for fast in (False, True):
        path, agent = make_ddqn_checkpoint(tmp / f"ddqn_tiny_fast{int(fast)}", fast)
        pol = load_checkpoint(path, "cpu")
        assert pol.algo == "ddqn" and pol.mode == "greedy", (pol.algo, pol.mode)
        assert pol.meta["fast_layers"] == fast and pol.meta["weights_only_load"], pol.meta
        assert pol.train_step == 0
        with torch.no_grad():
            for obs in batch:
                s = torch.from_numpy(obs).unsqueeze(0)
                assert torch.allclose(pol.net(s), agent.net(s)), "loaded Q values differ"
                assert pol(obs) == agent.greedy_action(obs)
        res[f"fast_layers={fast}"] = "ok"
    # a run folder resolves to its checkpoint_final.pt
    assert load_checkpoint(tmp / "ddqn_tiny_fast0", "cpu").path.endswith("checkpoint_final.pt")
    return res


def make_ppo_checkpoint(folder: Path) -> Path:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from baseline_ddqn.env import make_env
    from ppo_sb3.features import TutorialCNN

    venv = DummyVecEnv([lambda: make_env(level="1-1")])
    policy_kwargs = {"features_extractor_class": TutorialCNN, "net_arch": [], "normalize_images": True,
                     "share_features_extractor": True}
    model = PPO("CnnPolicy", venv, n_steps=16, batch_size=16, n_epochs=1, policy_kwargs=policy_kwargs,
                seed=0, device="cpu", verbose=0)
    model.learn(total_timesteps=16)  # exactly 1 rollout + 1 update
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checkpoint_final.zip"
    model.save(path)
    venv.close()
    return path, model


def check_ppo(tmp: Path) -> dict:
    from generalization.loaders import load_checkpoint

    path, model = make_ppo_checkpoint(tmp / "ppo_tiny")
    batch = _obs_batch()
    det = load_checkpoint(path, "cpu", ppo_mode="deterministic")
    assert det.algo == "ppo" and det.mode == "deterministic" and det.train_step == 16, (det.mode, det.meta)
    assert det.meta["features_extractor"] == "TutorialCNN"
    for obs in batch:
        assert det(obs) == int(model.predict(obs, deterministic=True)[0])

    def sample_run(pol, seed: int, ep: int, n: int = 200) -> list[int]:
        pol.begin_eval(seed)
        for _ in range(ep + 1):
            pol.on_episode_start()
        return [pol(batch[i % len(batch)]) for i in range(n)]

    smp = load_checkpoint(path, "cpu", ppo_mode="sampled")
    a = sample_run(smp, 1000, 0)
    b = sample_run(smp, 1000, 0)
    c = sample_run(smp, 1000, 1)
    assert a == b, "sampling not reproducible"
    assert a != c, "sampling does not change with the episode"
    with torch.no_grad():
        t, _ = smp.model.policy.obs_to_tensor(batch[0])
        p1 = float(smp.model.policy.get_distribution(t).distribution.probs[0, 1])
    share = sum(a[i] for i in range(0, 200, len(batch))) / len(range(0, 200, len(batch)))
    return {"train_step": det.train_step, "p_jump_obs0": round(p1, 3), "sampled_share_jump_obs0": round(share, 3)}


def check_cli(tmp: Path) -> dict:
    from generalization.evaluate_levels import CSV_NAME, main

    argv = ["--checkpoint", str(tmp / "ddqn_tiny_fast0" / "checkpoint_final.pt"),
            "--checkpoint", str(tmp / "ppo_tiny"),
            "--levels", "1-1,1-2", "--episodes", "1", "--max-steps-per-episode", str(SHORT),
            "--ppo-mode", "both", "--reference", "random", "--device", "cpu"]
    outs = []
    for name in ("run_a", "run_b"):
        out = tmp / name
        assert main(argv + ["--out", str(out)]) == 0
        outs.append(out)
    rows = [list(csv.DictReader(open(o / CSV_NAME, newline="", encoding="utf-8"))) for o in outs]
    summ = json.loads((outs[0] / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "finished", summ["status"]
    # 1 DDQN (greedy) + 1 PPO x 2 modes + 1 reference = 4 policies x 2 levels
    assert len(rows[0]) == 8 and len(summ["results"]) == 8, (len(rows[0]), len(summ["results"]))
    assert {r["level"] for r in rows[0]} == {"1-1", "1-2"}
    assert {(r["algo"], r["policy_mode"]) for r in rows[0]} == {
        ("ddqn", "greedy"), ("ppo", "deterministic"), ("ppo", "sampled"), ("reference", "random")}
    assert len(summ["generalization"]) == 4, summ["generalization"]
    g = summ["generalization"][0]
    assert {"gap", "ratio", "max_x_mean_base", "max_x_mean", "completion_gap"} <= set(g), g
    assert g["gap"] == round(g["max_x_mean_base"] - g["max_x_mean"], 2)
    assert all("random_max_x_mean" in x for x in summ["generalization"] if x["algo"] != "reference")
    assert rows[0] == rows[1], "two identical CLI runs gave different rows"
    # metrics.csv (listener rule): one aggregate row per evaluation, gaps match summary.json
    from generalization.evaluate_levels import METRICS_NAME
    met = list(csv.DictReader(open(outs[0] / METRICS_NAME, newline="", encoding="utf-8")))
    assert len(met) == len(summ["results"]), (len(met), len(summ["results"]))
    gaps = {(x["label"], x["policy_mode"], x["level"]): x["gap"] for x in summ["generalization"]}
    for m in met:
        want = gaps.get((m["label"], m["policy_mode"], m["level"]))
        assert (m["gap"] == "" if want is None else float(m["gap"]) == want), (m, want)
    # STOP: a stopped run writes no rows and says so
    out_s = tmp / "run_stop"
    out_s.mkdir()
    (out_s / "STOP").write_text("", encoding="utf-8")
    assert main(argv + ["--out", str(out_s)]) == 0
    s_stop = json.loads((out_s / "summary.json").read_text(encoding="utf-8"))
    n_stop = len(list(csv.DictReader(open(out_s / CSV_NAME, newline="", encoding="utf-8"))))
    assert s_stop["status"] == "stopped" and n_stop == 0, (s_stop["status"], n_stop)
    assert (out_s / METRICS_NAME).is_file(), "a stopped run must still write metrics.csv (header only)"
    return {"rows": len(rows[0]), "gaps": [(x["label"], x["policy_mode"], x["gap"], x["ratio"])
                                          for x in summ["generalization"]],
            "wall_time_s": summ["wall_time_s"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="stage-4 evaluator self-check")
    p.add_argument("--out", default=None, help="output folder (default MARIO_OUT; else a temp folder)")
    a = p.parse_args(argv)
    out_dir = a.out or os.environ.get("MARIO_OUT")
    tmp = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="gen_selfcheck_"))
    tmp.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = {}
    try:
        for name, fn in (("levels", check_levels), ("ddqn_loader", lambda: check_ddqn(tmp)),
                         ("ppo_loader", lambda: check_ppo(tmp)), ("cli", lambda: check_cli(tmp))):
            report[name] = fn()
            print(f"[ok] {name}: {report[name]}", flush=True)
        (tmp / "selfcheck.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print("generalization selfcheck: all checks passed", flush=True)
    finally:
        if not out_dir:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
