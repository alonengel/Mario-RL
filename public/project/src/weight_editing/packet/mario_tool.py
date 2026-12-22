"""Score and log hand-made edits of the network in base.npz. Read README.md first.

    python mario_tool.py status                      what has been used so far
    python mario_tool.py baseline                    score the unedited network (one scoring call)
    python mario_tool.py score FILE.npz              score a trial network (one scoring call)
    python mario_tool.py step FILE.npz --reasoning FILE.md --tokens N
                                                     log an edit step: saves everything and scores it (one call)
    python mario_tool.py tokens STEP N               fill in the tokens of a step that was logged with "unknown"

Every scoring call is written to log/ledger.jsonl BEFORE the game starts, so an interrupted call counts too.
Each ledger line contains the SHA256 of the line before it.
"""
import argparse
import contextlib
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LOG, LEDGER = ROOT / "log", ROOT / "log" / "ledger.jsonl"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
LEVEL, SEED, EPS, START_MAX, MAX_STEPS = "1-1", 3000, 0.05, 30, 2000
EPISODES = CONFIG["episodes"]
GRID = CONFIG.get("obs") == "grid"  # the input is a (4, 13, 16) map of the screen instead of pictures
CODE = CONFIG.get("obs") == "code"  # pictures -> a fixed compression model -> 32 numbers -> the network
NOOP = -1
BUTTONS = CONFIG.get("buttons", [["right"], ["right", "A"]])  # one entry per action
N_ACTIONS = len(BUTTONS)


class Refused(Exception):
    """The request breaks a rule of the experiment."""


@contextlib.contextmanager
def one_at_a_time():
    """An operating-system lock: gone as soon as the process ends, also when it is killed."""
    with open(ROOT / ".lock", "a+b") as f:
        f.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refused("another command is still running; wait for it to finish (nothing was counted)") from None
        yield


# --- the ledger ------------------------------------------------------------------------------
def read_ledger() -> tuple[list[dict], str]:
    """(all entries, SHA256 of the last line); raises Refused if a line was changed, removed or reordered."""
    entries, prev = [], ""
    for line in LEDGER.read_text(encoding="utf-8").splitlines() if LEDGER.is_file() else []:
        entry = json.loads(line)
        if entry["prev"] != prev:
            raise Refused(f"log/ledger.jsonl was changed by hand (entry {len(entries)})")
        prev = hashlib.sha256(line.encode()).hexdigest()
        entries.append(entry)
    return entries, prev


def ledger() -> list[dict]:
    return read_ledger()[0]


def append(**entry) -> None:
    _, prev = read_ledger()
    LOG.mkdir(exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"prev": prev, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}) + "\n")


def counts(entries: list[dict]) -> dict:
    n = {"calls": sum(e["event"] == "call_start" for e in entries),
         "calls_finished": sum(e["event"] == "call_end" for e in entries),
         "steps": sum(e["event"] == "step" for e in entries)}
    return {**n, "calls_left": CONFIG["max_calls"] - n["calls"], "steps_left": CONFIG["max_steps"] - n["steps"]}


# --- weights ---------------------------------------------------------------------------------
def read_npz(path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def weights_sha(w: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(w):
        h.update(k.encode() + str(w[k].shape).encode() + np.ascontiguousarray(w[k]).tobytes())
    return h.hexdigest()


def base_weights() -> dict[str, np.ndarray]:
    w = read_npz(ROOT / "base.npz")
    if weights_sha(w) != CONFIG["base_sha"]:
        raise Refused("base.npz was changed; it must stay the original network")
    return w


def check_edit(w: dict, base: dict, editable: list[str]) -> None:
    """Same arrays, finite float32, and every array that is not editable bit for bit unchanged."""
    if set(w) != set(base):
        raise Refused(f"array names differ from base.npz: {sorted(set(w) ^ set(base))}")
    for k, b in base.items():
        if w[k].dtype != np.float32 or w[k].shape != b.shape:
            raise Refused(f"{k}: expected float32 {b.shape}, got {w[k].dtype} {w[k].shape}")
        if not np.isfinite(w[k]).all():
            raise Refused(f"{k}: contains NaN or infinity")
        if k not in editable and w[k].tobytes() != b.tobytes():
            raise Refused(f"{k} is protected and must stay exactly as in base.npz; editable: {editable}")


def diff_of(w: dict, base: dict) -> tuple[dict, dict]:
    """(arrays: flat index, old and new value of each changed weight; per-array size statistics)."""
    arrays, stats = {}, {}
    for k, b in base.items():
        idx = np.flatnonzero(w[k].ravel() != b.ravel())
        if idx.size:
            old, new = b.ravel()[idx], w[k].ravel()[idx]
            arrays.update({f"{k}/index": idx, f"{k}/old": old, f"{k}/new": new})
            d = new.astype(np.float64) - old
            stats[k] = {"changed": int(idx.size), "of": int(b.size), "l2": float(np.sqrt((d * d).sum()))}
    return arrays, stats


def forward(w: dict, x):
    """torch: uint8 pictures (B, 4, 84, 84) -> (Q values (B, number of actions), hidden activations after ReLU).
    With a map as input: uint8 maps (B, 4, 13, 16)."""
    import torch
    import torch.nn.functional as F

    if CODE:  # the fixed compression model (arrays "0.*"), then the network (1, 3, 5)
        x = x.float().div_(255.0)
        for i, stride in ((0, 4), (2, 2), (4, 1)):
            x = F.relu(F.conv2d(x, w[f"0.enc_{i}_weight"], w[f"0.enc_{i}_bias"], stride=stride))
        code = (F.linear(x.flatten(1), w["0.enc_7_weight"], w["0.enc_7_bias"]) - w["0.code_mean"]) / w["0.code_std"]
        h1 = F.relu(F.linear(code, w["1.weight"], w["1.bias"]))
        h3 = F.relu(F.linear(h1, w["3.weight"], w["3.bias"]))
        return F.linear(h3, w["5.weight"], w["5.bias"]), torch.cat([code, h1, h3], dim=1)
    if GRID:
        x = (x.unsqueeze(2) == torch.arange(4, dtype=x.dtype).view(1, 1, -1, 1, 1)).float().flatten(1, 2)  # one-hot
        x = F.relu(F.conv2d(x, w["1.weight"], w["1.bias"], padding=1))
        x = F.relu(F.conv2d(x, w["3.weight"], w["3.bias"], stride=2, padding=1)).flatten(1)
        h = F.relu(F.linear(x, w["6.weight"], w["6.bias"]))
        return F.linear(h, w["8.weight"], w["8.bias"]), h
    x = x.float().div_(255.0)
    for i, stride in ((0, 4), (2, 2)):
        if f"{i}.conv.weight" in w:  # the stride x stride blocks of the input become channels, then a 2x2 conv
            x = F.conv2d(F.pixel_unshuffle(x, stride), w[f"{i}.conv.weight"], w[f"{i}.conv.bias"])
        else:
            x = F.conv2d(x, w[f"{i}.weight"], w[f"{i}.bias"], stride=stride)
        x = F.relu(x)
    x = F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)
    if "9.weight" in w:
        h = F.relu(F.linear(x, w["7.weight"], w["7.bias"]))
        return F.linear(h, w["9.weight"], w["9.bias"]), h

    def stream(name):
        hidden = F.relu(F.linear(x, w[f"7.{name}.0.weight"], w[f"7.{name}.0.bias"]))
        return F.linear(hidden, w[f"7.{name}.2.weight"], w[f"7.{name}.2.bias"]), hidden

    v, hv = stream("value")
    a, ha = stream("advantage")
    return v + a - a.mean(dim=1, keepdim=True), torch.cat([hv, ha], dim=1)


# --- the game --------------------------------------------------------------------------------
def make_env():
    import gym_super_mario_bros
    import gymnasium as gym
    import torch
    import torch.nn.functional as F
    from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation
    from nes_py.wrappers import JoypadSpace

    class Skip4(gym.Wrapper):
        def step(self, action):
            total = 0.0
            for _ in range(4):
                obs, r, term, trunc, info = self.env.step(action)
                total += float(r)
                if term or trunc:
                    break
            return obs, total, term, trunc, info

    class Resize(gym.ObservationWrapper):
        def __init__(self, env):
            super().__init__(env)
            self.observation_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)

        def observation(self, obs):
            x = torch.from_numpy(np.ascontiguousarray(obs)).float()[None, None]
            x = F.interpolate(x, size=(84, 84), mode="bilinear", antialias=True, align_corners=False)
            return x[0, 0].round_().clamp_(0, 255).to(torch.uint8).numpy()

    pad = JoypadSpace(gym_super_mario_bros.make(f"SuperMarioBros-{LEVEL}-v0"), BUTTONS)
    pad._action_map[NOOP] = 0  # no button: only used by the random start
    pad._action_meanings[NOOP] = "NOOP"
    if GRID:
        from grid import ObjectGridObservation

        return FrameStackObservation(ObjectGridObservation(Skip4(pad)), stack_size=4)
    return FrameStackObservation(Resize(GrayscaleObservation(Skip4(pad))), stack_size=4)


def random_start(env, rng):
    for redraw in range(11):  # drawn again if the start itself ends the game
        k = int(rng.integers(0, START_MAX + 1)) if redraw < 10 else 0
        obs, info = env.reset(seed=int(rng.integers(2**31 - 1)))
        max_x, ended = int(info.get("x_pos", 0)), False
        for _ in range(k):
            a = int(rng.integers(N_ACTIONS + 1))
            obs, _, term, trunc, info = env.step(NOOP if a == N_ACTIONS else a)
            max_x = max(max_x, int(info["x_pos"]))
            if term or trunc or info.get("flag_get"):
                ended = True
                break
        if not ended:
            return obs, int(info.get("x_pos", 0)), k, max_x


def play(w: dict, kind: str) -> dict:
    """One scoring call: the fixed test, counted and saved in log/calls/NNN."""
    base = base_weights()
    check_edit(w, base, CONFIG["editable"])
    n = counts(ledger())
    if n["calls_left"] < 1:
        raise Refused(f"no scoring calls left ({CONFIG['max_calls']} used)")
    call = n["calls"]
    arrays, stats = diff_of(w, base)
    append(event="call_start", call=call, kind=kind, weights_sha=weights_sha(w), diff=stats)
    folder = LOG / "calls" / f"{call:03d}"
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "weights.npz", **w)
    np.savez_compressed(folder / "diff.npz", **arrays)

    import torch

    torch.set_num_threads(1)
    tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
    rows, trace = [], {k: [] for k in ("episode", "step", "x_before", "q", "action", "random", "hidden", "picture")}
    env = make_env()
    try:
        for ep in range(EPISODES):
            rng = np.random.default_rng([SEED, ep])
            obs, x, k, max_x = random_start(env, rng)
            length, end = k, None
            while end is None:
                obs = np.asarray(obs)
                with torch.no_grad():
                    q, hidden = forward(tw, torch.from_numpy(obs.copy()).unsqueeze(0))
                rand = bool(rng.random() < EPS)
                action = int(rng.integers(N_ACTIONS)) if rand else int(q.argmax(dim=1).item())
                for key, v in (("episode", ep), ("step", length), ("x_before", x), ("q", q[0].numpy()),
                               ("action", action), ("random", rand),
                               ("hidden", hidden[0].numpy().astype(np.float32 if GRID or CODE else np.float16)), ("picture", obs[-1].copy())):
                    trace[key].append(v)
                obs, _, term, trunc, info = env.step(action)
                length, x = length + 1, int(info["x_pos"])
                max_x = max(max_x, x)
                if info.get("flag_get"):
                    end = "flag"
                elif term:
                    end = "died"
                elif trunc or length >= MAX_STEPS:
                    end = "time_limit"
            rows.append({"episode": ep, "start_steps": k, "length": length, "max_x": max_x, "end": end})
    finally:
        env.close()
    np.savez_compressed(folder / "trace.npz", **{k: np.asarray(v) for k, v in trace.items()})
    mx = [r["max_x"] for r in rows]
    result = {"call": call, "kind": kind, "score": round(float(np.mean(mx)), 2), "median": float(np.median(mx)),
              "max": max(mx), "finished_level": sum(r["end"] == "flag" for r in rows), "episodes": rows,
              "edit_size": stats}
    (folder / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    append(event="call_end", call=call, score=result["score"], finished_level=result["finished_level"])
    return result


# --- commands --------------------------------------------------------------------------------
def step(path, reasoning, tokens) -> dict:
    n = counts(ledger())
    if n["steps_left"] < 1:
        raise Refused(f"all {CONFIG['max_steps']} steps are used")
    text = Path(reasoning).read_text(encoding="utf-8")
    if not text.strip():
        raise Refused("the reasoning file is empty")
    w, base = read_npz(path), base_weights()
    check_edit(w, base, CONFIG["editable"])
    if not diff_of(w, base)[1]:
        raise Refused("this is the unedited network; use the command baseline")
    number = n["steps"] + 1
    result = play(w, "step")
    folder, call = LOG / "steps" / f"{number:02d}", LOG / "calls" / f"{result['call']:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(call / "weights.npz", folder / "network.npz")
    shutil.copy(call / "diff.npz", folder / "diff.npz")
    (folder / "reasoning.md").write_text(text, encoding="utf-8")
    record = {"step": number, "call": result["call"], "score": result["score"], "tokens": tokens,
              "edit_size": result["edit_size"]}
    (folder / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    append(event="step", step=number, call=result["call"], tokens=tokens,
           reasoning_sha=hashlib.sha256((folder / "reasoning.md").read_bytes()).hexdigest())
    return result


def tokens_arg(s: str):
    if s == "unknown":
        return s
    if int(s) < 0:
        raise ValueError
    return int(s)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("baseline")
    sub.add_parser("score").add_argument("npz")
    s = sub.add_parser("step")
    s.add_argument("npz")
    s.add_argument("--reasoning", required=True)
    s.add_argument("--tokens", required=True, type=tokens_arg, help='tokens used on this step, or "unknown"')
    t = sub.add_parser("tokens")
    t.add_argument("step", type=int)
    t.add_argument("n", type=tokens_arg)
    a = p.parse_args(argv)
    try:
        with contextlib.nullcontext() if a.cmd == "status" else one_at_a_time():
            return run(a)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


def run(a) -> int:
    result = None
    if a.cmd == "baseline":
        result = play(base_weights(), "baseline")
    elif a.cmd == "score":
        result = play(read_npz(a.npz), "score")
    elif a.cmd == "step":
        result = step(a.npz, a.reasoning, a.tokens)
    elif a.cmd == "tokens":
        if not 1 <= a.step <= counts(ledger())["steps"]:
            raise Refused(f"there is no step {a.step}")
        append(event="tokens", step=a.step, tokens=a.n)
    if result:
        for r in result["episodes"]:
            print(f"episode {r['episode']:2d}: reached x {r['max_x']:4d} in {r['length']:4d} decisions, {r['end']}")
        print(f"SCORE {result['score']} (mean x) | median {result['median']} | best {result['max']} | "
              f"finished {result['finished_level']}/{EPISODES} | call {result['call']:03d}")
    entries = ledger()
    ends = {e["call"]: e["score"] for e in entries if e["event"] == "call_end"}
    print(json.dumps(counts(entries)))
    if a.cmd == "status":
        for e in entries:
            if e["event"] == "call_start":
                print(f"call {e['call']:03d} {e['kind']:8s} score {ends.get(e['call'], 'interrupted')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
