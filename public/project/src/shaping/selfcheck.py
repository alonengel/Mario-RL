"""Deterministic checks of the reward variants (seconds, CPU only, no training).

    cd public/project/src && python -m shaping.selfcheck

1. unit (fake env, scripted info): dx clip, death and completion paid once, stall penalty starts
   on frame stall_frames + 1 and stops at a new best x, terms add up to the return, the default
   variant books the env's +-15 clip as a "clip" term.
2. placement: ShapedReward on top of SkipFrame is refused.
3. passthrough: make_shaped_env(variant="default") is step-for-step identical to
   baseline_ddqn.env.make_env (same observations, same rewards), Always-Right on 1-1.
4. Always-Right, shaped: dies at the first Goomba (x = 296, agent step 40); the death penalty
   fires once, the stall penalty never (Mario reaches a new best x on every frame).
5. Jump-then-right (jump on agent steps 26-30, then hold right): clears the Goomba, gets stuck
   at the first pipe (x ~ 434) and the stall penalty starts 240 frames after the last new best x.
   Run twice: identical numbers (the emulator is deterministic).
6. cli: --shaping KEY=VALUE overrides and a JSON --shaping-config build the right ShapingConfig;
   unknown keys, non-integer stall_frames and --shaping with --reward default are refused.
7. logging (what the trainers write, stage 3): mario_common.evaluate on make_shaped_env logs BOTH
   returns per episode - default_return (the 9.1.0 reward, = the numbers of checks 3-5) and
   shaped_return (+ its terms) - and the reward-independent indicators; the stuck-at-the-pipe
   episode is flagged "stall" by mario_common.hacking; the default variant leaves shaped_* empty.
8. trainer: a tiny baseline_ddqn.train run with --reward shaped writes default_return and
   shaped_return in metrics.csv and eval.csv, the full ShapingConfig in summary.json and the run
   name ddqn_shaped_1-1_s0 (ppo_sb3.selftest does the same for PPO).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .rewards import DEFAULT_TERMS, ShapedReward, ShapingConfig, make_shaped_env

CFG = ShapingConfig()


# -- 1. unit checks on a fake env -------------------------------------------------------------------

class FakeMario(gym.Env):
    """Replays a scripted list of (x_pos, flag_get, dying, env_reward_unclipped) per frame."""

    observation_space = gym.spaces.Discrete(1)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, script, x0: int = 40) -> None:
        self.script, self.x0, self.t = script, x0, 0

    def _info(self, x, flag=False, dying=False, unclipped=0.0):
        comps = {k: 0.0 for k in DEFAULT_TERMS}
        comps["progress"] = unclipped
        return dict(x_pos=x, flag_get=flag, is_dying=dying, is_dead=False,
                    reward_components=comps, reward_total_unclipped=unclipped)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return 0, self._info(self.x0)

    def step(self, action):
        x, flag, dying, unclipped = self.script[self.t]
        self.t += 1
        done = flag or dying or self.t == len(self.script)
        return 0, max(-15.0, min(15.0, unclipped)), done, False, self._info(x, flag, dying, unclipped)


def check_unit() -> None:
    c = ShapingConfig(stall_frames=3, stall_penalty=-1.0, time_cost=-0.5)
    # frames: +2, warp +100 (clipped to +5), back -100 (clipped to -5), 4 frames without a new
    # best x (stall on the 4th), new best x (stall stops), flag (completion once)
    xs = [42, 142, 42, 42, 43, 44, 45, 146, 147]
    script = [(x, False, False, 0.0) for x in xs] + [(148, True, False, 0.0)]
    env = ShapedReward(FakeMario(script), "shaped", c)
    env.reset()
    rewards, infos = [], []
    for _ in script:
        _, r, term, _, info = env.step(0)
        rewards.append(r)
        infos.append(info)
    s = infos[-1]["shaped_components"]
    # progress: +2 +5 -5 +0 +1 +1 +1 +5 +1 +1 = 12
    assert s["progress"] == 12.0, s
    # x_max is 142 from frame 2 on; frames 3..7 have no new best x (stall counter 1..5) -> the
    # penalty fires on frames 6 and 7 (counter 4 and 5 > 3); frame 8 (x 146) is a new best
    stall_frames = [i for i, inf in enumerate(infos) if inf["stall_frames"] > c.stall_frames]
    assert stall_frames == [5, 6], stall_frames
    assert s["stall"] == -2.0 and s["completion"] == c.completion_bonus and s["death"] == 0.0, s
    assert s["time"] == -0.5 * len(script), s
    assert abs(sum(rewards) - infos[-1]["shaped_return"]) < 1e-9
    assert abs(sum(s.values()) - infos[-1]["shaped_return"]) < 1e-9

    # death on two consecutive frames is paid once
    env = ShapedReward(FakeMario([(50, False, True, 0.0), (50, False, True, 0.0)]), "shaped", c)
    env.reset()
    env.step(0)
    _, _, _, _, info = env.step(0)
    assert info["shaped_components"]["death"] == c.death_penalty, info["shaped_components"]

    # default variant: reward untouched, the env clip is booked as its own term
    env = ShapedReward(FakeMario([(45, False, False, 20.0), (46, False, False, -23.0)]), "default")
    env.reset()
    r1 = env.step(0)[1]
    _, r2, _, _, info = env.step(0)
    s = info["shaped_components"]
    assert (r1, r2) == (15.0, -15.0) and s["clip"] == (15 - 20) + (-15 + 23), (r1, r2, s)
    assert sum(s.values()) == info["shaped_return"] == info["env_return"] == 0.0, s
    print("unit       dx clip, once-only death/completion, stall window, term sums, default clip: ok")


# -- 2. placement ---------------------------------------------------------------------------------------

def check_placement() -> None:
    from baseline_ddqn.env import SkipFrame

    try:
        ShapedReward(SkipFrame(FakeMario([(41, False, False, 1.0)])), "shaped")
    except ValueError:
        print("placement  ShapedReward on top of SkipFrame is refused: ok")
        return
    raise AssertionError("ShapedReward accepted a SkipFrame below it")


# -- 3-5. scripted rollouts on the real env -----------------------------------------------------------

def rollout(env: gym.Env, policy, max_steps: int) -> dict:
    """Play one episode from reset(seed=0); return per-step lists and the last info."""
    obs, info = env.reset(seed=0)
    observations, rewards, xs, stall_steps = [obs], [], [], []
    for t in range(max_steps):
        obs, r, term, trunc, info = env.step(policy(t))
        observations.append(obs)
        rewards.append(float(r))
        xs.append(int(info["x_pos"]))
        if info.get("stall_frames", 0) > CFG.stall_frames:
            stall_steps.append(t)
        if term or trunc:
            break
    return dict(obs=observations, rewards=rewards, xs=xs, info=info, steps=t + 1,
                terminated=bool(term), stall_steps=stall_steps)


def fmt(components: dict) -> str:
    return "  ".join(f"{k} {v:+.2f}" for k, v in components.items())


def always_right(t: int) -> int:
    return 0


def jump_then_right(t: int) -> int:
    return 1 if 26 <= t <= 30 else 0   # hop over the first Goomba, then hold right into the pipe


def check_passthrough() -> None:
    from baseline_ddqn.env import make_env

    a = rollout(make_env("1-1", seed=0), always_right, 200)
    b = rollout(make_shaped_env("1-1", variant="default", seed=0), always_right, 200)
    assert a["rewards"] == b["rewards"], "default variant changed the reward"
    assert a["steps"] == b["steps"] and all(np.array_equal(x, y) for x, y in zip(a["obs"], b["obs"]))
    info = b["info"]
    assert abs(sum(b["rewards"]) - info["shaped_return"]) < 1e-9
    assert abs(sum(info["shaped_components"].values()) - info["shaped_return"]) < 1e-9
    print(f"default    Always-Right: identical to baseline_ddqn.make_env for {b['steps']} steps "
          f"(obs + reward); return {sum(b['rewards']):.1f}, died at x {b['xs'][-1]}")
    print(f"           components: {fmt(info['shaped_components'])}")


def check_always_right_shaped() -> None:
    r = rollout(make_shaped_env("1-1", variant="shaped", seed=0), always_right, 200)
    info, s = r["info"], r["info"]["shaped_components"]
    assert r["terminated"] and info["is_dying"], "expected a death"
    assert 290 <= r["xs"][-1] <= 300, r["xs"][-1]
    assert s["death"] == CFG.death_penalty and s["stall"] == 0.0 and not r["stall_steps"], s
    assert abs(sum(r["rewards"]) - info["shaped_return"]) < 1e-9
    print(f"shaped     Always-Right: death penalty {s['death']:+.0f} at agent step {r['steps']}, "
          f"x {r['xs'][-1]}; stall never fires; shaped return {info['shaped_return']:.2f} "
          f"(env default return {info['env_return']:.1f})")
    print(f"           components: {fmt(s)}")


def check_stall(max_steps: int = 300) -> None:
    runs = [rollout(make_shaped_env("1-1", variant="shaped", seed=0), jump_then_right, max_steps)
            for _ in range(2)]
    a, b = runs
    assert a["rewards"] == b["rewards"] and a["xs"] == b["xs"], "two identical rollouts differ"
    info, s = a["info"], a["info"]["shaped_components"]
    best = max(a["xs"])
    last_new = a["xs"].index(best)            # agent step that first reached the best x
    assert not a["terminated"] and best < 500, (a["terminated"], best)
    assert a["stall_steps"], "stall penalty never fired"
    first = a["stall_steps"][0]
    # the counter is in frames: >240 frames after the last new best x = 61st agent step after it
    # (up to one step earlier: the last new best x can fall on any of a step's 4 frames)
    assert first - last_new in (CFG.stall_frames // 4, CFG.stall_frames // 4 + 1), (first, last_new)
    expect_stall = CFG.stall_penalty * (4 * max_steps - (4 * last_new + 4) - CFG.stall_frames)
    print(f"shaped     jump-then-right: best x {best} at agent step {last_new}, stuck there; "
          f"stall penalty from step {first} on ({len(a['stall_steps'])} of {max_steps} steps)")
    print(f"           components: {fmt(s)}")
    print(f"           stall sum {s['stall']:.2f} (about {expect_stall:.2f} expected); "
          f"shaped return {info['shaped_return']:.2f}, env default return {info['env_return']:.1f}; "
          "two runs identical")


def check_cli(tmp) -> None:
    import argparse
    import json
    from pathlib import Path

    from .cli import add_reward_args, resolve_reward_args

    def parse(argv):
        p = argparse.ArgumentParser()
        add_reward_args(p)
        return resolve_reward_args(p.parse_args(argv))

    assert parse([]) == ("default", None)
    v, c = parse(["--reward", "shaped", "--shaping", "death_penalty=-50", "--shaping", "stall_frames=120"])
    assert v == "shaped" and c == ShapingConfig(death_penalty=-50.0, stall_frames=120), c
    assert isinstance(c.stall_frames, int)
    f = Path(tmp) / "shaping.json"
    f.write_text(json.dumps({"completion_bonus": 250, "time_cost": 0}), encoding="utf-8")
    _, c = parse(["--reward", "shaped", "--shaping-config", str(f), "--shaping", "time_cost=-0.02"])
    assert c == ShapingConfig(completion_bonus=250.0, time_cost=-0.02), c   # the override wins
    for bad in (["--reward", "shaped", "--shaping", "nope=1"], ["--reward", "shaped", "--shaping", "stall_frames=1.5"],
                ["--shaping", "death_penalty=-50"]):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    print("cli        --shaping overrides, --shaping-config JSON (override wins), bad keys/types refused: ok")


def _jump_then_right_policy():
    t = {"n": 0}

    def policy(obs):
        a = jump_then_right(t["n"])
        t["n"] += 1
        return a

    return policy, lambda: t.update(n=0)


def check_logging() -> None:
    from mario_common import evaluate

    def run(variant, policy, steps, reset=None):
        res = evaluate(policy, make_env_fn=lambda: make_shaped_env("1-1", variant=variant), episodes=1, seed=0,
                       eps=0.0, random_start_max=0, max_steps_per_episode=steps, on_episode_start=reset,
                       shaping_config=CFG if variant == "shaped" else None)
        return res["rows"][0], res["aggregate"]

    row, agg = run("shaped", always_right, 200)
    assert row["default_return"] == 231.0 and abs(row["shaped_return"] - 154.4) < 0.05, row
    assert row["return"] == row["shaped_return"] and row["shaped_death"] == CFG.death_penalty, row
    assert agg["default_return_mean"] == 231.0 and "shaped_return_mean" in agg, agg
    print(f"logging    Always-Right shaped: return {row['return']} = shaped_return, default_return "
          f"{row['default_return']}; stall_frac {row['stall_frac']}, jump_frac {row['jump_frac']}, "
          f"time_left {row['time_left']}, flags '{row['hack_flags']}'")

    policy, reset = _jump_then_right_policy()
    row, _ = run("shaped", policy, 300, reset)
    assert row["default_return"] == 336.0 and abs(row["shaped_return"] - 310.0) < 0.5, row
    assert row["stall_frac"] > 0.7 and row["stall_tail"] >= 240 and "stall" in row["hack_flags"], row
    print(f"           jump-then-right shaped (stuck at the pipe): default_return {row['default_return']}, "
          f"shaped_return {row['shaped_return']}, stall_frac {row['stall_frac']}, stall_tail "
          f"{row['stall_tail']}, jump_frac {row['jump_frac']}, flags '{row['hack_flags']}'")

    row, _ = run("default", always_right, 200)
    assert row["return"] == row["default_return"] == 231.0 and row["shaped_return"] is None, row
    assert all(row[f"shaped_{t}"] is None for t in ("progress", "death", "stall")), row
    print("           default variant: default_return = return, shaped_* empty: ok")


def check_trainer(tmp) -> None:
    import csv
    import json
    from pathlib import Path

    from baseline_ddqn import train

    out = Path(tmp) / "ddqn_shaped"
    rc = train.main(["--out", str(out), "--reward", "shaped", "--shaping", "death_penalty=-50",
                     "--total-steps", "120", "--max-steps-per-episode", "50", "--burnin", "60",
                     "--device", "cpu", "--print-every", "0", "--save-every", "0",
                     "--eval-every", "120", "--eval-episodes", "1", "--eval-max-steps", "30",
                     "--no-eval-after-burnin"])
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(out / "metrics.csv", newline="", encoding="utf-8")))
    ev = list(csv.DictReader(open(out / "eval.csv", newline="", encoding="utf-8")))
    assert rc == 0 and s["status"] == "finished" and s["run_name"] == "ddqn_shaped_1-1_s0", s["run_name"]
    assert s["config"]["reward"]["shaping_config"] == ShapingConfig(death_penalty=-50).to_dict()
    assert "run_flags" in s["hacking"]
    for r in rows + ev:
        assert r["default_return"] != "" and r["shaped_return"] != "", r
        assert abs(float(r["return"]) - float(r["shaped_return"])) < 1e-3, r  # return = the training reward
    print(f"trainer    ddqn --reward shaped: {len(rows)} episodes + {len(ev)} eval row(s) with default_return "
          f"and shaped_return, e.g. return {rows[0]['return']} / default {rows[0]['default_return']}; "
          f"run_name {s['run_name']}, ShapingConfig in summary.json")


if __name__ == "__main__":
    import tempfile

    print(f"ShapingConfig: {CFG.to_dict()}")
    check_unit()
    check_placement()
    check_passthrough()
    check_always_right_shaped()
    check_stall()
    with tempfile.TemporaryDirectory(prefix="shaping_selfcheck_") as tmp:
        check_cli(tmp)
        check_logging()
        check_trainer(tmp)
    print("shaping selfcheck OK")
