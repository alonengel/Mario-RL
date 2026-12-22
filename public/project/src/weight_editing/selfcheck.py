"""Checks of weight editing and --init-from. CPU, one training process at a time, about 20 minutes.

    python public/project/scripts/weight_editing.py selfcheck [--networks FILE.pt ...] [--only NAME ...]

roundtrip   checkpoint -> .npz -> checkpoint: identical weights, Q values and actions on real pictures, through
            generalization.loaders; also the packet's own forward(). Plain, fast and dueling layouts + --networks
protected   edits of protected layers, NaN, wrong types and changed files are refused (and not scored), by the packet's
            tool and again by our side; every scoring call counts, interrupted ones too; limits hold
pipeline    packet -> a scripted edit -> random control (same size) -> final scorer; the packet's games equal
            mario_common.evaluate's; the final checkpoint trains with --init-from
zero        build --from-zero: the packet's map, network and games equal the project's; both controls have the same
            size; the final scorer, the loader and --init-from take the result
initfrom    both trainers really start from the given weights with a fresh optimizer; mismatches are refused
resume      a run with --init-from, hard-killed and resumed, equals an uninterrupted one; another file is refused
defaults    without the flag: bit-identical weights, logs and resume hash compared with origin/main
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import action_set

from . import final_score, random_control
from .build_packet import build
from .common import (DEV_SEED, check_arrays, evaluate_checkpoint, load_source, load_tool, read_attempt, read_manifest,
                     to_arrays, to_checkpoint)

N_ACTIONS = len(action_set.current())
FLAG = ["--actions", os.environ.get(action_set.ENV, "right2")]
PROJECT = Path(__file__).resolve().parents[2]
SCRIPTS = PROJECT / "scripts"
DDQN = ["--device", "cpu", "--torch-threads", "2", "--print-every", "0"]
PPO = ["--device", "cpu", "--torch-threads", "2", "--print-every", "0", "--vec-env", "dummy"]
SHORT = {"ddqn": (["--total-steps", "40", "--burnin", "1000"], "checkpoint_final.pt"),  # no learning
         "ppo": (["--total-steps", "16", "--n-envs", "1", "--n-steps", "16", "--batch-size", "16", "--lr", "0",
                  "--eval-every", "0"], "checkpoint_final.zip")}


def resume_tools():
    spec = importlib.util.spec_from_file_location("resume_check", SCRIPTS / "resume_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trainer(algo: str, out: Path, args: list, project: Path = PROJECT) -> list[str]:
    script = {"ddqn": "train_baseline_ddqn.py", "ppo": "train_ppo.py"}[algo]
    return [sys.executable, str(project / "scripts" / script), "--out", str(out),
            *map(str, args), *(FLAG if N_ACTIONS > 2 else []), *(DDQN if algo == "ddqn" else PPO)]


def call(cmd: list) -> tuple[int, str]:
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout + p.stderr


def train(algo: str, out: Path, args: list, project: Path = PROJECT) -> Path:
    rc, text = call(trainer(algo, out, args, project))
    assert rc == 0, text[-3000:]
    return out


def refused(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError(f"{fn.__name__} accepted {args}")


def new_checkpoint(path: Path, seed: int = 0, **cfg) -> Path:
    from baseline_ddqn.agent import DDQNAgent, DDQNConfig

    torch.manual_seed(seed)
    torch.save(DDQNAgent((4, 84, 84), N_ACTIONS, DDQNConfig(buffer_size=100, **cfg), torch.device("cpu")).checkpoint(), path)
    return path


def policy_of(zip_path: Path) -> dict:
    import zipfile

    with zipfile.ZipFile(zip_path) as z:
        return torch.load(io.BytesIO(z.read("policy.pth")), weights_only=True)


def equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# --- checks ----------------------------------------------------------------------------------
def check_roundtrip(tmp: Path, networks: list[Path]) -> str:
    from baseline_ddqn.env import make_env
    from generalization.loaders import load_checkpoint

    env, rng, pics = make_env("1-1"), np.random.default_rng(0), []
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        pics.append(np.asarray(obs).copy())
        obs, _, term, trunc, _ = env.step(int(rng.integers(N_ACTIONS)))
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    files = [new_checkpoint(tmp / "plain.pt"), new_checkpoint(tmp / "fast.pt", fast_layers=True),
             new_checkpoint(tmp / "duel.pt", dueling=True), *networks]
    for n, f in enumerate(files):
        m = build(f, tmp / f"rt{n}", tmp / f"rt{n}.json")
        tool = load_tool(tmp / f"rt{n}")
        ckpt = load_source(f)
        w = tool.read_npz(tmp / f"rt{n}" / "base.npz")
        torch.save(to_checkpoint(ckpt, w, {"arm": "test"}), tmp / "back.pt")
        a, b = load_checkpoint(f), load_checkpoint(tmp / "back.pt")
        online = {k: v for k, v in a.net.state_dict().items() if k.startswith("online.")}
        assert equal(online, {k: v for k, v in b.net.state_dict().items() if k.startswith("online.")})
        tw = {k: torch.from_numpy(v) for k, v in w.items()}
        for p in pics:
            assert a(p) == b(p)
            x = torch.from_numpy(p).unsqueeze(0)
            with torch.no_grad():
                assert torch.equal(a.net(x), tool.forward(tw, x.clone())[0]), f
        text = (tmp / f"rt{n}" / "README.md").read_text(encoding="utf-8")
        assert "@" not in text and str(f.parent) not in text and m["editable"]
    return f"{len(files)} networks x {len(pics)} pictures"


def check_protected(tmp: Path, networks: list[Path]) -> str:
    src = new_checkpoint(tmp / "src.pt")
    pk = tmp / "packet"
    build(src, pk, tmp / "m.json", episodes=1, max_steps=2, max_calls=4)
    m, ckpt, base = read_manifest(tmp / "m.json")
    cli = [sys.executable, pk / "mario_tool.py"]
    (pk / "work/why.md").write_text("because", encoding="utf-8")

    def status() -> dict:
        return json.loads(call([*cli, "status"])[1].splitlines()[0])

    def attempt(name: str, change) -> tuple[int, str]:
        w = {k: v.copy() for k, v in base.items()}
        change(w)
        np.savez(pk / f"work/{name}.npz", **w)
        return call([*cli, "step", pk / f"work/{name}.npz", "--reasoning", pk / "work/why.md", "--tokens", "5"])

    n = 0
    protected = [k for k in base if k not in m["editable"]]
    assert protected == ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
    for k in protected:  # the smallest possible change of one weight
        def nudge(w, k=k):
            w[k].flat[0] = np.nextafter(w[k].flat[0], np.float32(9))
        rc, text = attempt("bad", nudge)
        assert rc == 2 and "REFUSED" in text and k in text, text
        bad = {**base, k: base[k] + np.float32(1e-3)}
        assert "protected" in refused(check_arrays, bad, base, m["editable"])
        n += 1

    def drop(w):
        w.pop("9.bias")

    def nan(w):
        w["9.bias"][0] = np.nan

    def f64(w):
        w["9.bias"] = w["9.bias"].astype(np.float64)

    for name, change in (("drop", drop), ("nan", nan), ("f64", f64), ("same", lambda w: None)):
        rc, text = attempt(name, change)
        assert rc == 2 and "REFUSED" in text, (name, text)
        n += 1
    assert status()["calls"] == 0, "a refused edit was counted or scored"

    # two commands at once: one is refused and not counted, whichever order they start in
    pk2 = tmp / "packet2"
    build(src, pk2, tmp / "m2.json", episodes=1, max_steps=2, max_calls=4)
    ps = [subprocess.Popen([sys.executable, str(pk2 / "mario_tool.py"), "baseline"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True) for _ in range(4)]
    texts = [q.communicate()[0] for q in ps]
    rcs = sorted(q.returncode for q in ps)
    assert set(rcs) <= {0, 2} and 0 in rcs, (rcs, texts)
    entries = load_tool(pk2).ledger()
    assert sum(e["event"] == "call_start" for e in entries) == rcs.count(0) == len(list((pk2 / "log/calls").iterdir()))
    m2, _, base2 = read_manifest(tmp / "m2.json")
    assert read_attempt(pk2, m2, base2) == []

    # an interrupted call counts
    p = subprocess.Popen([str(c) for c in [*cli, "baseline"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while not (pk / "log/ledger.jsonl").is_file() and p.poll() is None:
        time.sleep(0.02)
    p.kill()
    p.wait()
    s = status()
    assert (s["calls"], s["calls_finished"]) == (1, 0), s

    def bias(w):
        w["9.bias"][1] += 1.0

    for k in (1, 2):
        rc, text = attempt("ok", bias)
        assert rc == 0 and "SCORE" in text, text
    d = pk / "log/steps/02"
    assert {x.name for x in d.iterdir()} == {"network.npz", "diff.npz", "reasoning.md", "record.json"}
    assert json.loads((d / "record.json").read_text())["tokens"] == 5
    rc, text = attempt("ok", bias)
    assert rc == 2 and "steps are used" in text
    assert call([*cli, "score", pk / "work/ok.npz"])[0] == 0
    rc, text = call([*cli, "score", pk / "work/ok.npz"])
    assert rc == 2 and "no scoring calls left" in text
    assert call([*cli, "tokens", "1", "77"])[0] == 0
    n += 3
    attempt_now = read_attempt(pk, m, base)  # one network scored 3 times = one edit; the interrupted baseline is none
    assert len(attempt_now) == 1 and attempt_now[0]["kind"] == "step"
    assert "over the limit" in refused(read_attempt, pk, {**m, "max_calls": 3}, base)

    # tampering is noticed by our side
    led = pk / "log/ledger.jsonl"
    good = led.read_text(encoding="utf-8")
    lines = good.splitlines(keepends=True)
    last = max(i for i, x in enumerate(lines) if '"call_start"' in x)
    led.write_text("".join(lines[:last]), encoding="utf-8", newline="\n")  # cut off the end: the chain still holds
    assert "do not match" in refused(read_attempt, pk, m, base)
    led.write_text("".join(lines[:2] + lines[3:]), encoding="utf-8", newline="\n")
    assert "changed by hand" in refused(read_attempt, pk, m, base)
    led.write_text(good, encoding="utf-8", newline="\n")
    saved = pk / "log/calls/001/weights.npz"
    np.savez(saved, **{**base, "9.bias": base["9.bias"] + np.float32(3)})
    assert "not the network that was scored" in refused(read_attempt, pk, m, base)
    (pk / "mario_tool.py").write_text("changed", encoding="utf-8")
    assert "was changed" in refused(read_attempt, pk, m, base)
    # where a packet may not go
    assert "inside the git repository" in refused(build, src, PROJECT / "nope", tmp / "n.json")
    assert "inside the packet" in refused(build, src, tmp / "p2", tmp / "p2/m.json")
    assert "already exists" in refused(build, src, pk, tmp / "n.json")
    assert not (PROJECT / "nope").exists()
    return f"{n + 6} refusals"


def check_pipeline(tmp: Path, networks: list[Path]) -> str:
    src = networks[0] if networks else new_checkpoint(tmp / "src.pt")
    pk = tmp / "packet"
    build(src, pk, tmp / "m.json", episodes=3)
    m, ckpt, base = read_manifest(tmp / "m.json")
    cli = [sys.executable, pk / "mario_tool.py"]
    rc, text = call([*cli, "baseline"])
    assert rc == 0, text
    ours = evaluate_checkpoint(src, DEV_SEED, 3)["rows"]
    theirs = json.loads((pk / "log/calls/000/result.json").read_text())["episodes"]
    for a, b in zip(ours, theirs):
        assert all(a[k] == b[k] for k in ("episode", "start_steps", "length", "max_x")), (a, b)
    # a scripted edit in place of the language model
    w = {k: v.copy() for k, v in base.items()}
    heads = [k for k in m["editable"] if base[k].ndim == 2]
    w[heads[0]][0, :40] += np.float32(0.01)
    w[m["editable"][-1]][1] += np.float32(0.3)
    np.savez(pk / "work/e.npz", **w)
    (pk / "work/why.md").write_text("test", encoding="utf-8")
    rc, text = call([*cli, "step", pk / "work/e.npz", "--reasoning",
                     pk / "work/why.md", "--tokens", "unknown"])
    assert rc == 0, text
    s = random_control.run(tmp / "m.json", pk, tmp / "rand")
    assert s["tries"] == 1
    r = s["records"][0]
    for k, d in r["agent_edit_size"].items():
        got = r["edit_size"][k]
        assert got["changed"] == d["changed"] and abs(got["l2"] / d["l2"] - 1) < 1e-3, (k, got, d)
    assert random_control.run(tmp / "m.json", pk, tmp / "rand") == s  # resumes without playing
    s2 = random_control.run(tmp / "m.json", pk, tmp / "rand2", kind="structured")
    r2 = s2["records"][0]
    for k, d in r2["agent_edit_size"].items():
        got = r2["edit_size"][k]
        assert got["changed"] == d["changed"] and abs(got["l2"] / d["l2"] - 1) < 1e-3, (k, got, d)
    moved = load_tool(pk).read_npz(tmp / "rand2" / f"try_{r2['call']:03d}.npz")
    k0 = heads[0]
    assert (moved[k0] != base[k0]).any(1).sum() == 1  # the edit of one unit is still an edit of one unit
    stale = json.loads((tmp / "rand/summary.json").read_text(encoding="utf-8"))
    (tmp / "stale").mkdir()
    (tmp / "stale/summary.json").write_text(json.dumps({**stale, "agent_shas": ["x"]}), encoding="utf-8")
    assert "not a control of this attempt" in refused(
        final_score.main, ["--manifest", str(tmp / "m.json"), "--out", str(tmp / "fs"), "--random", str(tmp / "stale")])
    # final scorer (one episode here instead of 30)
    before, final_score.FINAL_EPISODES = final_score.FINAL_EPISODES, 1
    try:
        for arm in (["--base"], ["--packet", str(pk)], ["--random", str(tmp / "rand")], ["--npz", str(pk / "work/e.npz")]):
            out = tmp / ("final" + arm[0])
            argv = ["--manifest", str(tmp / "m.json"), "--out", str(out), *arm]
            with contextlib.redirect_stdout(io.StringIO()):
                assert final_score.main(argv) == 0
            assert "measured once" in refused(final_score.main, argv)
            got = json.loads((out / "summary.json").read_text())
            assert got["protocol"]["seed"] == 1000 and got["protocol"]["level"] == "1-1"
        w["4.bias"][0] += np.float32(1)
        np.savez(tmp / "bad.npz", **w)
        assert "protected" in refused(final_score.main, ["--manifest", str(tmp / "m.json"), "--out", str(tmp / "fbad"),
                                                         "--npz", str(tmp / "bad.npz")])
    finally:
        final_score.FINAL_EPISODES = before
    edited = torch.load(tmp / "final--packet/checkpoint_final.pt", weights_only=True)
    cfg = ckpt["config"]
    flags = [f for f, on in (("--fast-layers", cfg.get("fast_layers")), ("--dueling", cfg.get("dueling"))) if on]
    out = train("ddqn", tmp / "c3", [*SHORT["ddqn"][0], *flags, "--init-from", tmp / "final--packet/checkpoint_final.pt"])
    got = torch.load(out / "checkpoint_final.pt", weights_only=True)["model"]
    assert equal(got, edited["model"])
    assert to_arrays({"model": got})["9.bias" if "9.bias" in base else m["editable"][-1]].tobytes() \
        != base["9.bias" if "9.bias" in base else m["editable"][-1]].tobytes()
    return f"source {src.name}; packet games = mario_common.evaluate; random size matches; init-from loads the result"


def check_zero(tmp: Path, networks: list[Path]) -> str:
    from baseline_ddqn.env import make_env
    from generalization.loaders import load_checkpoint

    from .build_packet import main as build_main
    from .reference_networks import JUMP, REFERENCES, RIGHT

    notes = []

    pk, mf = tmp / "packet", tmp / "m.json"
    with contextlib.redirect_stdout(io.StringIO()):
        build_main(["--from-zero", "--packet", str(pk), "--manifest", str(mf), "--episodes", "3", "--python", "python"])
    m, ckpt, base = read_manifest(mf)
    assert not any(v.any() for v in base.values()) and m["editable"] == list(base) and "grid.py" in m["files"]
    text = (pk / "README.md").read_text(encoding="utf-8")
    assert "@" not in text and str(tmp) not in text and "Mario-RL" not in text
    tool, cli = load_tool(pk), [sys.executable, pk / "mario_tool.py"]

    # a network with weights in every layer (in place of the language model): same Q values as the project's network
    rng = np.random.default_rng(0)
    w = {k: (rng.standard_normal(v.shape) * (rng.random(v.shape) < 0.3) * 0.1).astype(np.float32) for k, v in base.items()}
    env, maps = make_env("1-1", obs_type="grid"), []  # right and right + A only, with every button set: same maps
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        maps.append(torch.from_numpy(np.asarray(obs).copy()).unsqueeze(0))
        obs, _, term, trunc, _ = env.step((RIGHT, JUMP)[int(rng.integers(2))])
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    tw = {k: torch.from_numpy(v) for k, v in w.items()}  # shares memory with w
    with torch.no_grad():
        q = torch.cat([tool.forward(tw, x)[0] for x in maps])
    if N_ACTIONS == 2:
        w["8.bias"][0] += (q[:, 1] - q[:, 0]).median().item()  # so that it uses both actions
    else:
        w["8.bias"] -= q.median(0).values.numpy()
    torch.save(to_checkpoint(ckpt, w, {"arm": "test"}), tmp / "w.pt")
    pol = load_checkpoint(tmp / "w.pt")
    assert pol.obs_type == "grid"
    with torch.no_grad():
        assert all(torch.equal(pol.net(x), tool.forward(tw, x)[0]) for x in maps)

    # the packet's games are the project's, for the zero network and for this one
    np.savez(pk / "work/w.npz", **w)
    (pk / "work/why.md").write_text("test", encoding="utf-8")
    for cmd in (["baseline"], ["step", pk / "work/w.npz", "--reasoning", pk / "work/why.md", "--tokens", "1"]):
        rc, text = call([*cli, *cmd])
        assert rc == 0, text
    for i, pt in enumerate((m["checkpoint"], tmp / "w.pt")):
        theirs = json.loads((pk / f"log/calls/{i:03d}/result.json").read_text())["episodes"]
        for a, b in zip(evaluate_checkpoint(pt, DEV_SEED, 3)["rows"], theirs, strict=True):
            assert all(a[k] == b[k] for k in ("episode", "start_steps", "length", "max_x")), (a, b)
    trace = np.load(pk / "log/calls/000/trace.npz")
    assert trace["picture"].shape[1:] == (13, 16) and not trace["action"][~trace["random"]].any()  # equal Q: action 0

    played = np.load(pk / "log/calls/001/trace.npz")
    jumps = (played["action"][~played["random"]] != 0).mean()
    assert 0.05 < jumps and len(np.unique(played["action"][~played["random"]])) > 1 and (N_ACTIONS > 2 or jumps < 0.95), f"the test network uses one action only ({jumps})"

    for kind in ("scattered", "structured"):
        r = random_control.run(mf, pk, tmp / kind, kind=kind)["records"][0]
        assert r["edit_size"].keys() == r["agent_edit_size"].keys() == base.keys()
        for k, d in r["agent_edit_size"].items():
            got = r["edit_size"][k]
            assert got["changed"] == d["changed"] and abs(got["l2"] / d["l2"] - 1) < 1e-3, (kind, k, got, d)
    # sparse hand-written networks: most structured controls use both actions, and decide differently from the original
    maps_t = torch.cat(maps)
    for name, fn in REFERENCES.items():
        ref, both, other = fn(), 0, 0
        with torch.no_grad():
            own = tool.forward({k: torch.from_numpy(v) for k, v in ref.items()}, maps_t)[0].argmax(1)
        for seed in range(20):
            c = random_control.structured_edit(base, ref, np.random.default_rng(seed))
            assert {k: s["changed"] for k, s in tool.diff_of(c, base)[1].items()} == \
                {k: s["changed"] for k, s in tool.diff_of(ref, base)[1].items()}
            with torch.no_grad():
                a = tool.forward({k: torch.from_numpy(v) for k, v in c.items()}, maps_t)[0].argmax(1)
            both += len(a.unique()) > 1
            other += not torch.equal(a, own)
        assert both >= 10 and other >= 15, (name, both, other)
        notes.append(f"{name}: {both}/20 controls use both actions, {other}/20 decide differently")
    for bad in (["--packet", str(pk), "--manifest", str(tmp / "n.json")],
                ["--packet", str(tmp / "p9"), "--manifest", str(tmp / "p9/n.json")]):
        refused(build_main, ["--from-zero", "--python", "python", *bad])
    assert not (tmp / "n.zero.pt").exists() and not (tmp / "p9").exists()  # a refused build leaves nothing behind
    before, final_score.FINAL_EPISODES = final_score.FINAL_EPISODES, 1
    try:
        for arm in (["--base"], ["--packet", str(pk)], ["--random", str(tmp / "structured")]):
            with contextlib.redirect_stdout(io.StringIO()):
                assert final_score.main(["--manifest", str(mf), "--out", str(tmp / ("final" + arm[0])), *arm]) == 0
    finally:
        final_score.FINAL_EPISODES = before
    final = tmp / "final--packet/checkpoint_final.pt"
    out = train("ddqn", tmp / "c3", [*SHORT["ddqn"][0], "--obs-type", "grid", "--init-from", final])
    assert equal(*(torch.load(f, weights_only=True)["model"] for f in (out / "checkpoint_final.pt", final)))
    trained = {**ckpt, "model": {k: v + 1 for k, v in ckpt["model"].items()}}
    torch.save(trained, tmp / "trained.pt")
    load_source(tmp / "trained.pt")  # a trained single-head map network is accepted (arm C1 on the map agent, J13)
    torch.save({**ckpt, "model": {k: v for k, v in ckpt["model"].items() if ".8." not in k}}, tmp / "dueling.pt")
    assert "dueling head" in refused(load_source, tmp / "dueling.pt")
    return f"packet games = mario_common.evaluate; {len(maps)} maps; it takes another action than 0 in {jumps:.0%} of its decisions; control sizes match; {'; '.join(notes)}"


def check_initfrom(tmp: Path, networks: list[Path]) -> str:
    n = 0
    for algo, (args, name) in SHORT.items():
        src = train(algo, tmp / f"{algo}_src", [*args, "--seed", "11"]) / name
        plain = train(algo, tmp / f"{algo}_plain", [*args, "--seed", "5"]) / name
        run = train(algo, tmp / f"{algo}_init", [*args, "--seed", "5", "--init-from", src])
        info = json.loads((run / "summary.json").read_text(encoding="utf-8"))["config"]["init_from"]
        assert Path(info["path"]) == src.resolve() and len(info["sha256"]) == 64
        if algo == "ddqn":
            # make target differ from online in the source: online must win, in both networks
            c = torch.load(src, weights_only=True)
            c["model"] = {k: v + 1 if k.startswith("target.") else v for k, v in c["model"].items()}
            torch.save(c, tmp / "lag.pt")
            run = train(algo, tmp / "ddqn_lag", [*args, "--seed", "5", "--init-from", tmp / "lag.pt"])
            a, b, p = (torch.load(x, weights_only=True) for x in (src, run / name, plain))
            for net in ("online.", "target."):
                assert all(torch.equal(b["model"][net + k[7:]], v) for k, v in a["model"].items()
                           if k.startswith("online."))
            assert not b["optimizer"]["state"] and b["curr_step"] == 40
            assert not equal(b["model"], p["model"])
        else:
            assert equal(policy_of(src), policy_of(run / name)) and not equal(policy_of(plain), policy_of(run / name))
            # learning rate 0, so one optimizer state per tensor, from this run's 4 updates only
            import zipfile
            with zipfile.ZipFile(run / name) as z:
                opt = torch.load(io.BytesIO(z.read("policy.optimizer.pth")), weights_only=True)
            assert {int(s["step"]) for s in opt["state"].values()} == {4}
        n += 1
    src = {a: tmp / f"{a}_src" / SHORT[a][1] for a in SHORT}
    cases = [("ddqn", ["--init-from", src["ddqn"], "--dueling"], "different architecture"),
             ("ddqn", ["--init-from", src["ddqn"], "--fast-layers"], "different architecture"),
             ("ddqn", ["--init-from", src["ddqn"], "--obs-type", "grid"], "different architecture"),
             ("ddqn", ["--init-from", src["ppo"]], "not a DDQN checkpoint"),
             ("ddqn", ["--init-from", tmp / "missing.pt"], "no such file"),
             ("ppo", ["--init-from", src["ppo"], "--fast-layers"], "different architecture"),
             ("ppo", ["--init-from", src["ppo"], "--obs-type", "grid"], "different architecture"),
             ("ppo", ["--init-from", src["ddqn"]], "not a PPO checkpoint"),
             ("ppo", ["--init-from", src["ppo"], "--encoder", src["ddqn"]], "cannot be used with --encoder")]
    for i, (algo, extra, want) in enumerate(cases):
        rc, text = call(trainer(algo, tmp / f"bad{i}", [*SHORT[algo][0], *extra]))
        assert rc != 0 and want in text, (algo, extra, text[-1500:])
    return f"both trainers; {len(cases)} mismatches refused"


def check_resume(tmp: Path, networks: list[Path]) -> str:
    rt, notes = resume_tools(), []
    for algo, (args, name) in SHORT.items():
        src = train(algo, tmp / f"{algo}_src", [*args, "--seed", "11"]) / name
        cfg, every = (rt.DDQN, rt.DDQN_SNAP) if algo == "ddqn" else (rt.PPO, rt.PPO_SNAP)
        cfg = [*cfg, "--init-from", src]
        ref = train(algo, tmp / f"{algo}_ref", cfg)
        killed = tmp / f"{algo}_killed"
        cmd = trainer(algo, killed, [*cfg, "--snapshot-every", every])
        did = rt.run_killed(cmd, killed, 1, 1.0, tmp)
        assert "killed" in did[0], did
        ok, lines = rt.compare(ref, killed)
        assert ok, (did, lines)
        assert json.loads((killed / "summary.json").read_text())["snapshots"]["resumes"], "it did not resume"
        # the resume hash: the same file elsewhere is fine, another file is not
        part = tmp / f"{algo}_part"
        with open(tmp / f"{algo}_part.log", "w") as f:
            p = subprocess.Popen(trainer(algo, part, [*cfg, "--snapshot-every", every]), stdout=f, stderr=f)
            while p.poll() is None and not rt.snaps(part):
                time.sleep(0.3)
            rt.kill_tree(p)
        assert rt.snaps(part), "no snapshot"
        other = train(algo, tmp / f"{algo}_other", [*args, "--seed", "12"]) / name
        rc, text = call(trainer(algo, part, [*cfg[:-1], other, "--snapshot-every", every, "--resume"]))
        assert rc != 0 and "init_from_sha256" in text, text[-1500:]
        rc, text = call(trainer(algo, part, [*cfg[:-2], "--snapshot-every", every, "--resume"]))
        assert rc != 0 and "init_from_sha256" in text, text[-1500:]
        moved = Path(shutil.copy(src, tmp / f"{algo}_moved{src.suffix}"))
        rc, text = call(trainer(algo, part, [*cfg[:-1], moved, "--snapshot-every", every, "--resume"]))
        assert rc == 0, text[-1500:]
        ok, lines = rt.compare(ref, part)
        assert ok, lines
        notes.append(f"{algo}: {did[0]}; {' | '.join(lines)}")
    return "; ".join(notes)


def check_defaults(tmp: Path, networks: list[Path]) -> str:
    rt = resume_tools()
    git = ["git", "-C", str(PROJECT)]
    commit = subprocess.check_output([*git, "rev-parse", "origin/main"], text=True).strip()
    top = subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True).strip()
    tar = subprocess.check_output(["git", "-C", top, "archive", commit, "public/project"])
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(tmp / "main", filter="data")
    notes = []
    for algo, cfg in (("ddqn", rt.DDQN), ("ppo", rt.PPO)):
        args = [*cfg, "--snapshot-every", "1000000"]  # never reached; puts the resume hash in summary.json
        a = train(algo, tmp / f"{algo}_main", args, tmp / "main/public/project")
        b = train(algo, tmp / f"{algo}_here", args)
        ok, lines = rt.compare(a, b)
        assert ok, lines
        h = [json.loads((d / "summary.json").read_text(encoding="utf-8"))["snapshots"]["config_hash"] for d in (a, b)]
        assert h[0] == h[1], h
        notes.append(f"{algo}: {' | '.join(lines)} | resume hash {h[0]} in both")
    return f"origin/main {commit[:7]}; " + "; ".join(notes)


CHECKS = {"roundtrip": check_roundtrip, "protected": check_protected, "pipeline": check_pipeline, "zero": check_zero,
          "initfrom": check_initfrom, "resume": check_resume, "defaults": check_defaults}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="weight_editing.py selfcheck", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", nargs="*", default=[], help="also test these trained DDQN checkpoints (only read)")
    p.add_argument("--only", nargs="*", choices=list(CHECKS), default=list(CHECKS))
    a = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    failed = 0
    for name in a.only:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="wsp_", ignore_cleanup_errors=True) as tmp:
            try:
                print(f"PASS {name}: {CHECKS[name](Path(tmp), [Path(x).resolve() for x in a.networks])} "
                      f"({time.time() - t0:.0f} s)", flush=True)
            except Exception as exc:  # noqa: BLE001 (report, then go on with the other checks)
                import traceback

                failed += 1
                traceback.print_exc()
                print(f"FAIL {name}: {type(exc).__name__}: {exc} ({time.time() - t0:.0f} s)", flush=True)
    print("weight_editing.selfcheck:", "ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0
