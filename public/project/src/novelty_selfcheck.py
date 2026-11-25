"""Quick checks for the stage-6 novelty options (a few minutes on CPU; tiny runs, nothing worth keeping).

    python public/project/src/novelty_selfcheck.py [--out DIR] [--skip-runs]   (as a file)
    python -m novelty_selfcheck                                                  (from public/project/src)

1. aug: baseline_ddqn.augment.RandomShift equals replicate-pad + crop (F.pad) for every sample, on
   uint8 and float; the same seed gives the same shifts; s and s' get independent shifts; a
   state_dict round trip continues the same stream; the global torch RNG is not touched.
2. train starts: TrainStarts.reset(e) is reproducible per (seed, episode), equals the evaluator's
   _random_start with np.random.default_rng([seed, TAG_START, e]), differs across episodes and
   seeds, keeps the prefix in 0..max and does not touch the global numpy RNG.
3. sticky: StickyActions matches the semantics of Alon's eval-time wrapper (alon/compute/
   eval_variants.py, re-implemented here from its code: repeat the previously executed action with
   probability p, never on the first step) for the same Generator; repeat rate close to p.
4. DDQN runs (tiny, CPU): every stage-6 flag at once trains and finishes; summary.json records
   config.run + config.train_perturbation + the new totals; the evaluation protocol is the
   default one (eps 0.05, mixed starts 0..30, seed 1000); the default run's resume hash equals
   the hash computed without the stage-6 args (= the code before them).
5. PPO runs (tiny, CPU, DummyVecEnv): --normalize-reward --no-normalize-advantage --clip-range-vf
   build VecNormalize(norm_obs=False, norm_reward=True, gamma) above VecMonitor; SB3 gets
   normalize_advantage False and clip_range_vf; checkpoint_final.vecnormalize.pkl loads back with
   the same statistics; the VecNormalize snapshot state round-trips; evaluation is unchanged.
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
Bit-identity of the default runs with main and kill/resume equality are checked by
public/project/scripts/resume_check.py (--extra "<flags>") and the stage-6 README's procedure.
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F


def check_aug(cuda: bool = False) -> dict:
    from baseline_ddqn.augment import RandomShift

    x = torch.randint(0, 256, (16, 4, 84, 84), dtype=torch.uint8)
    g_before = torch.get_rng_state()
    pad = 4
    aug = RandomShift(pad, seed=0, device=torch.device("cpu"))
    ref_gen = torch.Generator().manual_seed(aug.seed)
    y = aug(x)
    off = torch.randint(0, 2 * pad + 1, (16, 2), generator=ref_gen)
    padded = F.pad(x.float(), (pad, pad, pad, pad), mode="replicate")
    for b in range(16):
        dy, dx = int(off[b, 0]), int(off[b, 1])
        assert torch.equal(padded[b, :, dy:dy + 84, dx:dx + 84], y[b].float()), b
    assert y.dtype == torch.uint8 and y.shape == x.shape
    assert torch.equal(aug(x.float()), aug_ref(x.float(), ref_gen, pad)), "float input"
    # same seed -> same stream; s and s' independent; state round trip
    a1, a2 = RandomShift(pad, 7, torch.device("cpu")), RandomShift(pad, 7, torch.device("cpu"))
    assert torch.equal(a1(x), a2(x))
    s_aug, ns_aug = a1(x), a1(x)
    assert not torch.equal(s_aug, ns_aug), "s and s' must get independent shifts"
    st = a1.state_dict()
    nxt = a1(x)
    a3 = RandomShift(pad, 7, torch.device("cpu"))
    a3.load_state_dict(st)
    assert torch.equal(a3(x), nxt) and a3.calls == a1.calls
    assert not torch.equal(RandomShift(pad, 8, torch.device("cpu"))(x), RandomShift(pad, 7, torch.device("cpu"))(x))
    assert torch.equal(torch.get_rng_state(), g_before), "the global torch RNG was touched"
    # the agent hook: same sampled batch indices with and without augmentation
    from baseline_ddqn.agent import DDQNAgent, DDQNConfig

    res = {"replicate_pad_crop_equal": True, "independent_s_next_s": True, "state_round_trip": True}
    if cuda and torch.cuda.is_available():
        ag = RandomShift(pad, 0, torch.device("cuda"))
        yc = ag(x.cuda())
        assert torch.equal(yc.cpu(), RandomShift(pad, 0, torch.device("cuda"))(x.cuda()).cpu())
        res["cuda"] = "same-seed reproducible on the GPU"
    cfg = DDQNConfig(burnin=0, batch_size=4, buffer_size=64, learn_every=1)
    rng_after = []
    for use_aug in (False, True):
        agent = DDQNAgent((4, 84, 84), 2, cfg, torch.device("cpu"), seed=0)
        if use_aug:
            agent.augment = RandomShift(pad, 0, torch.device("cpu"))
        st0 = np.random.default_rng(1).integers(0, 256, (4, 84, 84), dtype=np.uint8)
        s = st0
        for t in range(8):
            ns = np.concatenate([s[1:], np.full((1, 84, 84), t, np.uint8)])
            agent.curr_step += 1
            agent.cache(s, ns, t % 2, 1.0, False)
            agent.learn()
            s = ns
        rng_after.append(agent.rng.bit_generator.state["state"]["state"])
    assert rng_after[0] == rng_after[1], "augmentation changed the replay sampling RNG"
    res["replay_rng_untouched"] = True
    return res


def aug_ref(x, gen, pad):
    b = x.shape[0]
    off = torch.randint(0, 2 * pad + 1, (b, 2), generator=gen)
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return torch.stack([padded[i, :, int(off[i, 0]):int(off[i, 0]) + 84, int(off[i, 1]):int(off[i, 1]) + 84]
                        for i in range(b)])


def check_train_starts() -> dict:
    from baseline_ddqn.env import make_env
    from mario_common.evaluate import _random_start
    from mario_common.train_perturb import TAG_START, TrainStarts

    np_before = np.random.get_state()[1].copy()
    env = make_env(level="1-1")
    ts = TrainStarts(env, seed=0, mode="mixed", max_steps=30)
    o1, i1, k1, r1 = ts.reset(3)
    o2, i2, k2, r2 = ts.reset(3)
    assert np.array_equal(o1, o2) and (k1, r1) == (k2, r2) and i1["x_pos"] == i2["x_pos"]
    ref = _random_start(env, np.random.default_rng([0, TAG_START, 3]), 2, 30, "mixed")
    assert np.array_equal(ref[0], o1) and ref[2] == k1
    ks = [ts.reset(e)[2] for e in range(12)]
    assert all(0 <= k <= 30 for k in ks) and len(set(ks)) > 3, ks
    other = TrainStarts(env, seed=1, mode="mixed", max_steps=30)
    ks1 = [other.reset(e)[2] for e in range(12)]
    assert ks1 != ks, "seeds 0 and 1 drew the same prefixes"
    env.close()
    assert np.array_equal(np.random.get_state()[1], np_before), "the global numpy RNG was touched"
    return {"prefix_lengths_seed0": ks, "prefix_lengths_seed1": ks1}


def check_sticky() -> dict:
    from mario_common.train_perturb import StickyActions

    class AlonSticky:  # the step() logic of alon/compute/eval_variants.py StickyActions
        def __init__(self, prob, rng):
            self.prob, self.prev, self.rng = prob, None, rng

        def step(self, action):
            if self.prev is not None and self.rng.random() < self.prob:
                action = self.prev
            self.prev = action
            return action

    chosen = np.random.default_rng(5).integers(0, 2, 5000).tolist()
    mine = StickyActions(seed=0, prob=0.25)
    mine.begin(0)
    alon = AlonSticky(0.25, np.random.default_rng([0, 0x534B, 0]))
    ex_m = [mine(a) for a in chosen]
    ex_a = [alon.step(a) for a in chosen]
    assert ex_m == ex_a, "semantics differ from Alon's wrapper"
    rate = mine.repeats / (len(chosen) - 1)
    assert 0.22 < rate < 0.28, rate
    mine.begin(0)
    assert mine.prev is None and mine(chosen[0]) == chosen[0], "the first step of an episode is never sticky"
    return {"repeat_rate": round(rate, 4), "same_as_alon_wrapper": True}


def check_ddqn_runs(out: Path) -> dict:
    from baseline_ddqn import train as dtrain
    from mario_common.snapshot import config_hash, trajectory_config

    common = ["--total-steps", "400", "--burnin", "100", "--buffer-size", "500", "--sync-every", "200",
              "--eval-every", "200", "--eval-episodes", "1", "--eval-max-steps", "60", "--print-every", "0",
              "--save-every", "0", "--device", "cpu", "--seed", "4"]
    run = out / "ddqn_all"
    assert dtrain.main(["--out", str(run), *common, "--aug", "shift", "--train-start-mode", "mixed",
                        "--train-sticky", "0.25"]) == 0
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished", s["status"]
    tp = s["config"]["train_perturbation"]
    assert tp["aug"]["pad"] == 4 and tp["train_starts"]["mode"] == "mixed" and tp["train_sticky"]["prob"] == 0.25
    assert (s["config"]["run"]["aug"], s["config"]["run"]["train_start_mode"], s["config"]["run"]["train_sticky"]) \
        == ("shift", "mixed", 0.25)
    t = s["totals"]
    assert t["aug_batches"] == 2 * t["updates"] > 0, t
    assert t["train_start_steps"] > 0 and t["sticky_repeats"] > 0, t
    proto = s["eval"]["protocol"]
    assert (proto["eps"], proto["start_mode"], proto["random_start_max"], proto["seed"]) == (0.05, "mixed", 30, 1000)
    # the default args leave the resume hash as it was before the stage-6 args existed
    a = dtrain.parse_args(["--out", str(out / "x"), *common])
    excl = dtrain.HASH_EXCLUDE + dtrain.novelty_hash_exclude(a)
    old = {k: v for k, v in vars(a).items() if k not in dtrain.NOVELTY_DEFAULTS}
    assert config_hash(trajectory_config(a, excl)) == config_hash(trajectory_config(argparse.Namespace(**old),
                                                                                    dtrain.HASH_EXCLUDE))
    b = dtrain.parse_args(["--out", str(out / "x"), *common, "--train-sticky", "0.25"])
    assert "train_sticky" in trajectory_config(b, dtrain.HASH_EXCLUDE + dtrain.novelty_hash_exclude(b))
    return {"totals": {k: t[k] for k in ("updates", "aug_batches", "train_start_steps", "train_start_redraws",
                                         "sticky_repeats")}, "eval_protocol_default": True,
            "default_resume_hash_unchanged": True}


def check_ppo_runs(out: Path) -> dict:
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from mario_common.snapshot import config_hash, trajectory_config
    from ppo_sb3 import train as ptrain

    common = ["--total-steps", "256", "--n-envs", "2", "--n-steps", "64", "--batch-size", "64", "--n-epochs", "1",
              "--vec-env", "dummy", "--eval-every", "128", "--eval-episodes", "1", "--eval-max-steps", "40",
              "--print-every", "0", "--device", "cpu", "--seed", "1"]
    flags = ["--normalize-reward", "--no-normalize-advantage", "--clip-range-vf", "0.2", "--reward-scale", "0.5"]
    a = ptrain.parse_args(["--out", str(out / "ppo_x"), *common, *flags])
    venv = ptrain.build_vec_env(a)
    vn = ptrain.find_vec_normalize(venv)
    assert isinstance(vn, VecNormalize) and not vn.norm_obs and vn.norm_reward and vn.gamma == a.gamma
    assert isinstance(vn.venv, ptrain.VecScaleReward) and isinstance(vn.venv.venv, VecMonitor)
    venv.reset()
    for _ in range(5):
        venv.step(np.array([1, 0]))
    st = ptrain.vec_normalize_state(vn)
    venv2 = ptrain.build_vec_env(a)
    vn2 = ptrain.find_vec_normalize(venv2)
    ptrain.load_vec_normalize_state(vn2, st)
    assert vn2.ret_rms.count == vn.ret_rms.count and np.array_equal(vn2.returns, vn.returns)
    venv.close()
    venv2.close()
    assert ptrain.find_vec_normalize(ptrain.build_vec_env(ptrain.parse_args(["--out", "y", *common]))) is None

    run = out / "ppo_nov"
    assert ptrain.main(["--out", str(run), *common, *flags]) == 0
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished"
    nov = s["config"]["ppo_novelty"]
    assert nov["normalize_reward"]["norm_reward"] and nov["normalize_advantage"] is False and nov["clip_range_vf"] == 0.2
    pkl = run / "checkpoint_final.vecnormalize.pkl"
    assert pkl.exists() and (run / "checkpoint_step128.vecnormalize.pkl").exists()
    from stable_baselines3.common.vec_env import DummyVecEnv
    from baseline_ddqn.env import make_env

    loaded = VecNormalize.load(str(pkl), DummyVecEnv([lambda: make_env(level="1-1")]))
    assert loaded.ret_rms.count > 1 and not loaded.norm_obs
    loaded.close()
    proto = s["eval_protocol"]
    assert (proto["eps"], proto["start_mode"], proto["random_start_max"], proto["seed"]) == (0.05, "mixed", 30, 1000)
    d = ptrain.parse_args(["--out", "y", *common])
    old = {k: v for k, v in vars(d).items() if k not in ptrain.NOVELTY_DEFAULTS}
    assert config_hash(trajectory_config(d, ptrain.HASH_EXCLUDE + ptrain.novelty_hash_exclude(d))) == \
        config_hash(trajectory_config(argparse.Namespace(**old), ptrain.HASH_EXCLUDE))
    return {"vecnormalize_count": round(float(loaded.ret_rms.count), 1), "eval_protocol_default": True,
            "default_resume_hash_unchanged": True}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"))
    p.add_argument("--skip-runs", action="store_true", help="only the unit checks 1-3")
    p.add_argument("--cuda", action="store_true", help="also check the augmentation on the GPU (default: CPU only)")
    a = p.parse_args(argv)
    tmp = a.out is None
    out = Path(a.out or tempfile.mkdtemp(prefix="novelty_selfcheck_")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    try:
        for name, fn in (("aug", lambda: check_aug(a.cuda)), ("train_starts", check_train_starts), ("sticky", check_sticky)):
            results[name] = fn()
            print(f"[novelty_selfcheck] {name}: OK {results[name]}", flush=True)
        if not a.skip_runs:
            results["ddqn_runs"] = check_ddqn_runs(out)
            print(f"[novelty_selfcheck] ddqn_runs: OK {results['ddqn_runs']}", flush=True)
            results["ppo_runs"] = check_ppo_runs(out)
            print(f"[novelty_selfcheck] ppo_runs: OK {results['ppo_runs']}", flush=True)
        (out / "novelty_selfcheck.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
        print("[novelty_selfcheck] ALL OK", flush=True)
    finally:
        if tmp:
            shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
