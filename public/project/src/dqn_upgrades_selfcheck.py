"""Checks for the course-L09 DQN upgrades, --n-step and --dueling (a minute or two on CPU).

    python public/project/src/dqn_upgrades_selfcheck.py [--out DIR] [--skip-runs]   (as a file)
    python -m dqn_upgrades_selfcheck                                                  (from public/project/src)

1. n-step targets: CompactReplayBuffer.nstep_targets() for every live transition, n = 1, 2, 3, 5,
   equals a brute-force walk over the raw transition list (episodes that terminate, episodes that
   are truncated, a buffer that wraps several times); sample_nstep() returns the brute-force states,
   next states, actions, returns, terminated flags and discounts for the slots sample() would draw;
   with n = 1 it returns exactly sample()'s tensors, and discount gamma.
2. one-step target: td_target(..., discount=None) is the code before the change; with discount =
   gamma per sample it gives the same numbers.
3. dueling: Q = V + A - mean(A) from the two streams; --fast-layers gives the same outputs from the
   same seed; the default net is built exactly as the tutorial's (same parameters from the same
   seed); a dueling checkpoint loads back through generalization.loaders.load_ddqn with the same
   outputs, and a mismatch between config and weights is refused.
4. defaults: DDQNConfig().to_dict() has exactly the fields of the code before the change, and the
   default args leave the resume hash as it was.
5. DDQN run (tiny, CPU): --n-step 3 --dueling trains and finishes; summary.json records both;
   checkpoint_final.pt loads as a dueling net.
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
Bit-identity of default runs with main, and kill/resume equality with the new flags, are checked
with public/project/scripts/resume_check.py (--extra "--n-step 3 --dueling") and paired short runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # run as a file: put public/project/src on the import path
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn

from baseline_ddqn.agent import DDQNAgent, DDQNConfig
from baseline_ddqn.compact_replay import CompactReplayBuffer
from baseline_ddqn.net import MarioNet, build_cnn

CPU = torch.device("cpu")
OLD_CONFIG_KEYS = ["gamma", "lr", "batch_size", "buffer_size", "burnin", "learn_every", "sync_every", "eps_start",
                   "eps_decay", "eps_min", "eps_schedule", "eps_linear_steps", "fast_layers", "fused_adam"]


# --- 1. n-step targets --------------------------------------------------------------------------
def synthetic_stream(rng: np.random.Generator, n: int, k: int = 4, hw=(6, 6)) -> list[dict]:
    """Transitions of random episodes: 1-14 steps, 60 % end terminated, the rest truncated (the next
    episode starts from a fresh stack, as after an env reset)."""
    out, ep = [], 0
    while len(out) < n:
        length, terminated = int(rng.integers(1, 15)), bool(rng.random() < 0.6)
        state = rng.integers(0, 256, size=(k, *hw), dtype=np.uint8)
        for i in range(length):
            nxt = np.concatenate([state[1:], rng.integers(0, 256, size=(1, *hw), dtype=np.uint8)], axis=0)
            out.append({"state": state, "action": int(rng.integers(2)), "reward": float(np.float32(rng.normal())),
                        "next_state": nxt, "done": terminated and i == length - 1, "ep": ep})
            state = nxt
        ep += 1
    return out[:n]


def brute_nstep(trans: list[dict], t: int, n: int, gamma: float, n_added: int):
    ret, disc, m, term = 0.0, 1.0, 0, False
    while True:
        tr = trans[t + m]
        ret += disc * np.float64(np.float32(tr["reward"]))
        disc *= gamma
        m += 1
        if tr["done"]:
            term = True
            break
        if m == n or t + m >= n_added or trans[t + m]["ep"] != trans[t]["ep"]:
            break
    last = t + m - 1
    return ret, disc, term, last, trans[last]["next_state"]


def check_nstep(gamma: float = 0.9) -> dict:
    rng = np.random.default_rng(11)
    trans = synthetic_stream(rng, 400)
    cap, batch = 50, 16
    buf = CompactReplayBuffer(cap, trans[0]["state"].shape, np.random.default_rng(7))
    n_checked = n_sampled = 0
    for i, tr in enumerate(trans):
        buf.add(tr["state"], tr["action"], tr["reward"], tr["next_state"], tr["done"])
        if not (i % 23 == 22 or i == len(trans) - 1) or len(buf) < batch:
            continue
        n_added = i + 1
        live = np.arange(n_added - len(buf), n_added)
        for n in (1, 2, 3, 5):
            ret, disc, term, last = buf.nstep_targets(live, n, gamma)
            for j, t in enumerate(live):
                r, d, te, la, _ = brute_nstep(trans, int(t), n, gamma, n_added)
                assert abs(ret[j] - r) <= 1e-12 and abs(disc[j] - d) <= 1e-15, (i, n, t, ret[j], r, disc[j], d)
                assert bool(term[j]) == te and int(last[j]) == la, (i, n, t, term[j], te, last[j], la)
                n_checked += 1
        st = copy.deepcopy(buf.rng.bit_generator.state)
        one = buf.sample(batch, CPU)
        buf.rng.bit_generator.state = copy.deepcopy(st)
        one_n = buf.sample_nstep(batch, CPU, 1, gamma)
        for a, b in zip(one, one_n[:5]):  # n = 1: exactly sample()'s tensors
            assert torch.equal(a, b), "sample_nstep(n=1) differs from sample()"
        assert torch.equal(one_n[5], torch.full((batch,), gamma, dtype=torch.float32))
        buf.rng.bit_generator.state = copy.deepcopy(st)
        s, ns, act, ret, term, disc = buf.sample_nstep(batch, CPU, 3, gamma)
        buf.rng.bit_generator.state = copy.deepcopy(st)
        idx = buf.rng.integers(0, buf.size, size=batch)  # the slots that call drew
        for j, slot in enumerate(idx):
            t = buf._abs(int(slot))
            r, d, te, la, nxt = brute_nstep(trans, t, 3, gamma, n_added)
            assert np.array_equal(s[j].numpy(), trans[t]["state"]) and np.array_equal(ns[j].numpy(), nxt)
            assert int(act[j]) == trans[t]["action"] and bool(term[j]) == te
            assert float(ret[j]) == float(np.float32(r)) and float(disc[j]) == float(np.float32(d))
            n_sampled += 1
    return {"targets_checked": n_checked, "samples_checked": n_sampled, "wraps": len(trans) // cap}


# --- 2. one-step target unchanged -------------------------------------------------------------------
def check_td_target(gamma: float = 0.9) -> dict:
    torch.manual_seed(0)
    agent = DDQNAgent((4, 84, 84), 2, DDQNConfig(buffer_size=64, gamma=gamma), CPU, seed=0)
    x = torch.randint(0, 256, (8, 4, 84, 84), dtype=torch.uint8)
    r = torch.randn(8)
    done = torch.tensor([0, 1, 0, 0, 1, 0, 0, 0], dtype=torch.bool)
    old = agent.td_target(r, x, done)
    new = agent.td_target(r, x, done, torch.full((8,), gamma, dtype=torch.float32))
    assert torch.allclose(old, new, rtol=0, atol=1e-6), (old, new)
    return {"bitwise_equal": bool(torch.equal(old, new))}


# --- 3. dueling ------------------------------------------------------------------------------
def tutorial_cnn(c: int, n_actions: int) -> nn.Sequential:
    """build_cnn as it was before --dueling (the tutorial's CNN)."""
    return nn.Sequential(nn.Conv2d(c, 32, kernel_size=8, stride=4), nn.ReLU(), nn.Conv2d(32, 64, kernel_size=4, stride=2),
                         nn.ReLU(), nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(), nn.Flatten(),
                         nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, n_actions))


def check_dueling(out: Path) -> dict:
    from generalization.loaders import load_ddqn

    x = torch.randint(0, 256, (5, 4, 84, 84), dtype=torch.uint8)
    torch.manual_seed(3)
    a = tutorial_cnn(4, 2)
    torch.manual_seed(3)
    b = build_cnn(4, 2)
    assert [k for k in a.state_dict()] == [k for k in b.state_dict()]
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()), "default net changed"
    torch.manual_seed(5)
    std = MarioNet((4, 84, 84), 2, dueling=True)
    torch.manual_seed(5)
    fast = MarioNet((4, 84, 84), 2, fast_layers=True, dueling=True)
    with torch.no_grad():
        q = std(x)
        feats = std.online[:7](x.float() / 255.0)
        head = std.online[7]
        v, adv = head.value(feats), head.advantage(feats)
        assert q.shape == (5, 2) and torch.allclose(q, v + adv - adv.mean(dim=1, keepdim=True), atol=1e-6)
        assert torch.allclose(q, fast(x), atol=1e-5), "fast layers differ (dueling)"
    keys = list(std.state_dict())
    assert keys[-1].endswith("advantage.2.bias") and [k for k in keys if k.endswith(".weight")][-1].endswith(
        "advantage.2.weight"), keys[-4:]
    loaded = {}
    for name, dueling in (("plain", False), ("dueling", True)):
        torch.manual_seed(9)
        ag = DDQNAgent((4, 84, 84), 2, DDQNConfig(buffer_size=64, dueling=dueling), CPU, seed=0)
        path = out / f"ckpt_{name}.pt"
        torch.save(ag.checkpoint(), path)
        pol = load_ddqn(path, CPU)
        with torch.no_grad():
            assert torch.equal(pol.net(x), ag.net(x)), name
        assert pol.meta["dueling"] is dueling and pol.meta["config"].get("dueling", False) is dueling
        loaded[name] = pol.meta["dueling"]
    bad = torch.load(out / "ckpt_dueling.pt", weights_only=True)
    bad["config"].pop("dueling")
    torch.save(bad, out / "ckpt_bad.pt")
    try:
        load_ddqn(out / "ckpt_bad.pt", CPU)
        raise AssertionError("a dueling checkpoint whose config says not dueling was accepted")
    except ValueError:
        pass
    return {"fast_layers_equal": True, "loader_round_trip": loaded, "mismatch_refused": True}


# --- 4. defaults -------------------------------------------------------------------------------
def check_defaults(out: Path) -> dict:
    import argparse as ap

    from baseline_ddqn import train as dtrain
    from mario_common.snapshot import config_hash, trajectory_config

    assert list(DDQNConfig().to_dict()) == OLD_CONFIG_KEYS, list(DDQNConfig().to_dict())
    d = DDQNConfig(n_step=3, dueling=True).to_dict()
    assert d["n_step"] == 3 and d["dueling"] is True and list(d)[:len(OLD_CONFIG_KEYS)] == OLD_CONFIG_KEYS
    common = ["--total-steps", "400", "--device", "cpu", "--seed", "4"]
    a = dtrain.parse_args(["--out", str(out / "x"), *common])
    excl = dtrain.HASH_EXCLUDE + dtrain.novelty_hash_exclude(a)
    old = {k: v for k, v in vars(a).items() if k not in dtrain.NOVELTY_DEFAULTS}
    assert config_hash(trajectory_config(a, excl, extra={"agent": DDQNConfig().to_dict()})) == config_hash(
        trajectory_config(ap.Namespace(**old), dtrain.HASH_EXCLUDE, extra={"agent": DDQNConfig().to_dict()}))
    b = dtrain.parse_args(["--out", str(out / "x"), *common, "--n-step", "3", "--dueling"])
    tb = trajectory_config(b, dtrain.HASH_EXCLUDE + dtrain.novelty_hash_exclude(b))
    assert "n_step" in tb and "dueling" in tb
    return {"config_keys_unchanged": True, "default_resume_hash_unchanged": True}


# --- 5. a tiny run ------------------------------------------------------------------------------
def check_ddqn_run(out: Path) -> dict:
    from baseline_ddqn import train as dtrain
    from generalization.loaders import load_ddqn

    common = ["--total-steps", "400", "--burnin", "100", "--buffer-size", "500", "--sync-every", "200",
              "--eval-every", "200", "--eval-episodes", "1", "--eval-max-steps", "60", "--print-every", "0",
              "--save-every", "0", "--device", "cpu", "--seed", "4"]
    run = out / "ddqn_nstep_dueling"
    assert dtrain.main(["--out", str(run), *common, "--n-step", "3", "--dueling"]) == 0
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished", s["status"]
    assert s["config"]["agent"]["n_step"] == 3 and s["config"]["agent"]["dueling"] is True
    assert s["config"]["run"]["n_step"] == 3 and s["config"]["run"]["dueling"] is True
    assert s["totals"]["updates"] > 0, s["totals"]
    pol = load_ddqn(run / "checkpoint_final.pt", CPU)
    assert pol.meta["dueling"] is True
    return {"updates": s["totals"]["updates"], "final_max_x_mean": s["eval"]["final"]["aggregate"].get("max_x_mean")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"))
    p.add_argument("--skip-runs", action="store_true", help="only the unit checks 1-4")
    a = p.parse_args(argv)
    tmp = a.out is None
    out = Path(a.out or tempfile.mkdtemp(prefix="dqn_upgrades_selfcheck_")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    try:
        for name, fn in (("nstep", check_nstep), ("td_target", check_td_target), ("dueling", lambda: check_dueling(out)),
                         ("defaults", lambda: check_defaults(out))):
            results[name] = fn()
            print(f"[dqn_upgrades_selfcheck] {name}: OK {results[name]}", flush=True)
        if not a.skip_runs:
            results["ddqn_run"] = check_ddqn_run(out)
            print(f"[dqn_upgrades_selfcheck] ddqn_run: OK {results['ddqn_run']}", flush=True)
        (out / "dqn_upgrades_selfcheck.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
        print("[dqn_upgrades_selfcheck] ALL OK", flush=True)
    finally:
        if tmp:
            shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
