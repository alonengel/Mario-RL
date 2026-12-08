"""Checks for innovation_eval on tiny fresh networks (about a minute, CPU; needs no downloaded network).

    python -m innovation_eval.selfcheck        (from public/project/src), or run it as a file

1. recolor: the input is never changed; each condition changes the pixels it should.
2. env: the control env gives evaluate() rows identical to the stock env; a recolored env has the same
   dynamics (random play: identical rows) and different observations.
3. hybrid: beta 0 = the PPO parent and beta inf = the DDQN parent, action by action and in evaluate() rows;
   the preference formula on numbers.
4. reserved levels are refused; a finished job is skipped; a wrong checksum raises, a missing file is skipped.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from innovation_eval import PROTOCOL, check_level, find_network, is_done, write_csv

SHORT = {**PROTOCOL, "max_steps_per_episode": 80}


def check_recolor() -> None:
    import gym_super_mario_bros

    from innovation_eval.recolor import CONDITIONS, SKY_11, recolor

    env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
    rgb = np.array(env.reset(seed=0)[0])
    env.close()
    sky = (rgb == SKY_11).all(-1)
    assert sky.mean() > 0.5, sky.mean()
    before = rgb.copy()
    out = {c: recolor(rgb, c) for c in CONDITIONS}
    assert (rgb == before).all(), "recolor changed its input"
    assert (out["control"] == rgb).all()
    d = out["dark_sky"]
    assert (d[sky] == 0).all() and (d[~sky] == rgb[~sky]).all()
    p = out["palette_1-2"]
    assert (p[sky] == 0).all() and (p[(rgb == (228, 92, 16)).all(-1)] == (0, 136, 136)).all()
    assert (out["inverted"].astype(int) + rgb == 255).all()
    assert out["brightness_0.8"].max() == 201


def check_env() -> None:
    from generalization.loaders import make_reference
    from innovation_eval.recolor import CONDITIONS, make_recolored_env
    from mario_common.evaluate import evaluate

    first = {}

    def rows(condition):
        pol, seen = make_reference("random"), []
        pol.begin_eval(1000)

        def act(obs):
            seen.append(np.asarray(obs).copy())
            return pol(obs)

        kw = {} if condition is None else {"make_env_fn": lambda: make_recolored_env(condition)}
        r = evaluate(act, episodes=2, seed=1000, on_episode_start=pol.on_episode_start, **SHORT, **kw)["rows"]
        first[condition] = np.stack(seen)
        return r

    stock = rows(None)
    for c in CONDITIONS:
        assert rows(c) == stock, f"{c}: dynamics differ"
        assert (first[c] == first[None]).all() == (c == "control"), c


def check_hybrid(tmp: Path) -> None:
    from generalization.loaders import load_checkpoint
    from generalization.selfcheck import _obs_batch, make_ddqn_checkpoint, make_ppo_checkpoint
    from innovation_eval.hybrid import HybridPolicy, preference
    from mario_common.evaluate import evaluate

    lp, q = np.log([0.6, 0.4]), np.array([10.0, 14.0])
    assert np.allclose(preference(lp, q, 0.5, 2.0), lp + np.array([-0.5, 0.5]))
    assert preference(lp, q, 0, 2.0).argmax() == 0 and preference(lp, q, 0.5, 2.0).argmax() == 1
    ddqn = make_ddqn_checkpoint(tmp / "ddqn", False)[0]
    ppo = make_ppo_checkpoint(tmp / "ppo")
    ppo = ppo[0] if isinstance(ppo, tuple) else ppo
    for parent, beta in ((ppo, 0.0), (ddqn, float("inf"))):
        pol, hyb = load_checkpoint(parent), HybridPolicy(ppo, ddqn, beta)
        hyb.on_episode_start()
        assert all(pol(o) == hyb(o) for o in _obs_batch())
        hyb.stats.clear()
        a = evaluate(pol, episodes=2, seed=2000, **SHORT)["rows"]
        b = evaluate(hyb, episodes=2, seed=2000, on_episode_start=hyb.on_episode_start, **SHORT)["rows"]
        assert a == b and len(hyb.stats) == 2


def check_jobs(tmp: Path) -> None:
    try:
        check_level("5-1")
        raise AssertionError("5-1 accepted")
    except ValueError:
        pass
    f = tmp / "a.csv"
    assert not is_done(f, 1)
    write_csv(f, [{"max_x": 1}])
    assert is_done(f, 1)
    run = tmp / "post" / "run"
    run.mkdir(parents=True)
    assert find_network(tmp, "post/run")[0] is None
    (run / "checkpoint_final.pt.part").write_bytes(b"x")
    assert find_network(tmp, "post/run")[0] is None
    (run / "checkpoint_final.pt").write_bytes(b"x")
    sums = run.parent / "SHA256SUMS.txt"
    sums.write_text(hashlib.sha256(b"x").hexdigest() + "  run/checkpoint_final.pt\n")
    assert find_network(tmp, "post/run")[0]
    sums.write_text("0" * 64 + "  run/checkpoint_final.pt\n")
    try:
        find_network(tmp, "post/run")
        raise RuntimeError("wrong checksum accepted")
    except ValueError:
        pass


def main() -> int:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for name, fn in (("recolor", check_recolor), ("env", check_env),
                         ("hybrid", lambda: check_hybrid(tmp)), ("jobs", lambda: check_jobs(tmp))):
            fn()
            print(f"ok {name}", flush=True)
    print("innovation_eval selfcheck: all ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
