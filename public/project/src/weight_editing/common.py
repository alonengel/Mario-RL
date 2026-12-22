"""Networks as .npz, checkpoints, the manifest, and the project's own evaluation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

import action_set

PACKET_FILES = Path(__file__).with_name("packet")
GRID_DIM = (4, 13, 16)
DEV_SEED, FINAL_SEED, FINAL_EPISODES, LEVEL = 3000, 1000, 30, "1-1"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tool(folder):
    """Import mario_tool.py from a packet folder (a fresh module each time; leaves no __pycache__ there)."""
    spec = importlib.util.spec_from_file_location("mario_tool_packet", Path(folder) / "mario_tool.py")
    mod = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = before
    return mod


def load_source(path) -> dict:
    """A pixel DDQN checkpoint (also on our frozen code, J14), a trained single-head object-grid one (arm C1 on the map agent, J13), or the all-zero
    object-grid one of build --from-zero; refuses anything else."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(ckpt, dict) or "model" not in ckpt or tuple(ckpt["state_dim"]) not in ((4, 84, 84), GRID_DIM)
            or ckpt["n_actions"] != len(action_set.current())):
        raise SystemExit(f"{path}: not a {len(action_set.current())}-action pixel DDQN checkpoint (--actions picks the buttons)")
    if is_grid(ckpt) and "online.8.weight" not in ckpt["model"]:
        raise SystemExit(f"{path}: an object-grid network with a dueling head; only the single head is supported")
    return ckpt


def is_grid(ckpt: dict) -> bool:
    return tuple(ckpt["state_dim"]) == GRID_DIM


def frozen(key: str) -> bool:
    """The fixed compression model inside a code network (arm C2 on our compression, J14): never editable."""
    return key.startswith(("0.enc_", "0.code_"))


def is_zero(arrays: dict) -> bool:
    """The all-zero network of write-from-zero (arm C2); a fixed compression model inside it does not count."""
    return not any(np.any(v) for k, v in arrays.items() if not frozen(k))


def is_code(ckpt: dict) -> bool:
    return "online.0.code_mean" in ckpt["model"]


def zero_checkpoint(encoder=None) -> dict:
    """The object-grid DDQN network (baseline_ddqn, single head) with every weight 0: write-from-zero starts here.
    encoder (J14): instead, the network on our frozen 32-number code (train.py --encoder); the code is kept, the rest is 0."""
    from baseline_ddqn.agent import DDQNAgent, DDQNConfig

    if encoder is None:
        ckpt = DDQNAgent(GRID_DIM, len(action_set.current()), DDQNConfig(buffer_size=100, obs_type="grid"), torch.device("cpu")).checkpoint()
    else:
        from state_encoder.models import file_sha256, load_encoder_file

        agent = DDQNAgent((4, 84, 84), len(action_set.current()), DDQNConfig(buffer_size=100, encoder=file_sha256(encoder)), torch.device("cpu"))
        agent.net.online[0].load(load_encoder_file(encoder))
        agent.net.sync_target()
        ckpt = agent.checkpoint()
    ckpt["model"] = {k: v if frozen(k.split(".", 1)[1]) else torch.zeros_like(v) for k, v in ckpt["model"].items()}
    return ckpt


def to_arrays(ckpt: dict) -> dict[str, np.ndarray]:
    return {k[len("online."):]: v.numpy().copy() for k, v in ckpt["model"].items() if k.startswith("online.")}


def to_checkpoint(ckpt: dict, arrays: dict, note: dict) -> dict:
    """The source checkpoint with these weights in online and target. No optimizer state: it fits the old weights."""
    model = {f"{net}.{k}": torch.from_numpy(v.copy()) for net in ("online", "target") for k, v in arrays.items()}
    if set(model) != set(ckpt["model"]):
        raise SystemExit("the arrays do not match the source network")
    keep = ("exploration_rate", "curr_step", "n_updates", "config", "state_dim", "n_actions")
    return {"model": {k: model[k] for k in ckpt["model"]}, **{k: ckpt[k] for k in keep}, "weight_editing": note}


def read_manifest(path) -> tuple[dict, dict, dict]:
    """(manifest, source checkpoint, original arrays), checked against the recorded checksum."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if m.get("buttons", action_set.SETS["right2"]) != action_set.current():
        raise SystemExit(f"{path} was built with other buttons; pass the same --actions as for build")
    if sha256(m["checkpoint"]) != m["checkpoint_sha256"]:
        raise SystemExit(f"{m['checkpoint']} is not the network the packet was built from")
    ckpt = load_source(m["checkpoint"])
    return m, ckpt, to_arrays(ckpt)


def check_files(packet, manifest: dict) -> None:
    for name, sha in manifest["files"].items():
        if sha256(Path(packet) / name) != sha:
            raise SystemExit(f"{Path(packet) / name} was changed after the packet was built")


def check_arrays(arrays: dict, base: dict, editable: list[str]) -> None:
    """The packet's rule again, on our side, against the original checkpoint."""
    if set(arrays) != set(base):
        raise SystemExit(f"array names differ from the original: {sorted(set(arrays) ^ set(base))}")
    for k, b in base.items():
        a = arrays[k]
        if a.dtype != np.float32 or a.shape != b.shape or not np.isfinite(a).all():
            raise SystemExit(f"{k}: not finite float32 {b.shape}")
        if k not in editable and a.tobytes() != b.tobytes():
            raise SystemExit(f"{k} is a protected layer and was changed")


def read_attempt(packet, manifest: dict, base: dict) -> list[dict]:
    """The agent's scored edits, oldest first: {call, kind, score, weights, weights_sha, diff}. A network scored twice
    is one edit (the test is deterministic). Checks everything it can: the packet's own files (before running any of
    them), the ledger chain, the limits, the saved calls, every network, the protected arrays."""
    packet = Path(packet)
    check_files(packet, manifest)
    tool = load_tool(packet)
    try:
        entries = tool.ledger()
    except tool.Refused as exc:
        raise SystemExit(f"{packet}: {exc}") from exc
    starts = [e["call"] for e in entries if e["event"] == "call_start"]
    folders = sorted(int(d.name) for d in (packet / "log" / "calls").glob("*"))
    if starts != list(range(len(starts))) or not set(folders) <= set(starts):  # a killed call may lack its folder
        raise SystemExit(f"{packet}: the ledger's calls {starts} and the saved calls {folders} do not match")
    n = tool.counts(entries)
    if n["calls"] > manifest["max_calls"] or n["steps"] > manifest["max_steps"]:
        raise SystemExit(f"{packet}: over the limit: {n}")
    ends = {e["call"]: e for e in entries if e["event"] == "call_end"}
    out, seen = [], {}
    for e in entries:
        if e["event"] != "call_start" or e["call"] not in ends:
            continue
        path = packet / "log" / "calls" / f"{e['call']:03d}" / "weights.npz"
        w = tool.read_npz(path)
        if tool.weights_sha(w) != e["weights_sha"]:
            raise SystemExit(f"{path} is not the network that was scored")
        check_arrays(w, base, manifest["editable"])
        _, stats = tool.diff_of(w, base)
        sha, score = e["weights_sha"], ends[e["call"]]["score"]
        if sha in seen:
            if seen[sha]["score"] != score:
                raise SystemExit(f"{path}: the same network has two scores, {seen[sha]['score']} and {score}")
            if e["kind"] == "step":
                seen[sha]["kind"] = "step"
        elif stats:
            seen[sha] = {"call": e["call"], "kind": e["kind"], "score": score, "weights": w, "weights_sha": sha,
                         "diff": stats}
            out.append(seen[sha])
    return out


def evaluate_checkpoint(path, seed: int, episodes: int) -> dict:
    """The project's evaluator and loader (not the packet's code): level 1-1, eps 0.05, mixed starts, 2000 steps."""
    from generalization.loaders import load_checkpoint
    from mario_common.evaluate import evaluate

    torch.set_num_threads(1)
    policy = load_checkpoint(path, "cpu")
    return evaluate(policy, episodes=episodes, seed=seed, eps=0.05, random_start_max=30,
                    start_mode="mixed", max_steps_per_episode=2000, level=LEVEL, obs_type=policy.obs_type)


def write_json(path, obj) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)
