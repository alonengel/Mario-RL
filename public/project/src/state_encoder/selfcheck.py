"""Quick checks for the frozen state encoders and PPO's --encoder (a few minutes on CPU; tiny runs).

    python public/project/src/state_encoder/selfcheck.py [--out DIR]   (as a file)
    python -m state_encoder.selfcheck                                    (from public/project/src)

1. models: FrozenCode loaded from an encoder file = (Encoder - mean) / std; it has buffers only (no
   parameters, no gradient); make_encoder is seeded and leaves the global RNG alone; bad files are refused.
2. data: a tiny collected dataset rebuilds the env's stacks (collect_stream checks every one of them);
   windows stop at the end of the episode; train and validation share no episode; a level other than 1-1
   and 1-2 is refused.
3. training: one tiny epoch of every kind on it; all start from the same weights; the trained ones moved,
   "random" did not; the target of `next` gets no gradient; the linear probes recover a planted signal.
4. resume hash: the default args leave it as it was before --encoder; with --encoder the path is not in
   it; the encoder's SHA256 is (a resume with another encoder file is refused).
5. PPO (tiny, CPU, DummyVecEnv): --encoder trains and finishes; only the MLP and the heads are in the
   optimizer, they moved, the encoder did not; generalization.loaders.load_ppo loads the checkpoint
   alone (encoder file deleted) with the same encoder and the same actions as a fresh FrozenCode + MLP.
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "state_encoder"

import numpy as np
import torch

PPO = ["--total-steps", "256", "--n-envs", "2", "--n-steps", "64", "--batch-size", "64", "--n-epochs", "1",
       "--vec-env", "dummy", "--eval-every", "128", "--eval-episodes", "1", "--eval-max-steps", "40",
       "--print-every", "0", "--device", "cpu", "--seed", "1", "--normalize-reward"]


def refused(fn, exc=(ValueError, SystemExit)) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def check_models(out: Path) -> dict:
    from .models import CODE_DIM, FrozenCode, load_encoder_file, make_encoder, save_encoder_file

    before = torch.get_rng_state()
    a, b, c = make_encoder(0), make_encoder(0), make_encoder(1)
    assert torch.equal(torch.get_rng_state(), before), "the global torch RNG was touched"
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not torch.equal(a.net[0].weight, c.net[0].weight)
    mean, std = torch.randn(CODE_DIM), torch.rand(CODE_DIM) + 0.1
    path = out / "enc.pt"
    save_encoder_file(path, "random", a, mean, std, {"note": "selfcheck"})
    f = FrozenCode()
    f.load(load_encoder_file(path))
    x = torch.rand(5, 4, 84, 84, requires_grad=True)
    y = f(x)
    assert torch.allclose(y, (a(x) - mean) / std, atol=1e-5) and not y.requires_grad
    assert not list(f.parameters()) and len(f.state_dict()) == 10
    torch.save({"format": "something else"}, out / "bad.pt")
    assert refused(lambda: load_encoder_file(out / "bad.pt"))
    return {"frozen_numbers": sum(t.numel() for t in f.buffers())}


def check_data(out: Path) -> dict:
    from .data import Dataset, collect_stream, save_dataset

    spec = {"name": "r", "level": "1-1", "checkpoint": None, "eps": 1.0, "steps": 900, "seed": 0}
    assert refused(lambda: collect_stream({**spec, "level": "1-3"}))
    meta = save_dataset(out / "data", [collect_stream({**spec, "seed": s}) for s in range(3)])
    # few episodes here: make every 4th one validation
    idx = dict(np.load(out / "data" / "index.npz"))
    idx["ep_val"] = np.arange(len(idx["ep_val"])) % 4 == 3
    np.savez(out / "data" / "index.npz", **idx)
    ds = Dataset(out / "data")
    assert meta["transitions"] == 2700 and len(ds.transition_indices("all")) == 2700
    tr, va = ds.obs_indices("train"), ds.obs_indices("val")
    assert len(tr) + len(va) == meta["frames"] and not set(ds.index["episode"][tr]) & set(ds.index["episode"][va])
    e0, e1 = int(ds.index["ep_start"][1]), int(ds.index["ep_start"][1] + ds.index["ep_steps"][1])
    i = torch.tensor([e0, e0 + 5, e1 - 2])
    st = ds.stacks(i)
    assert all(torch.equal(st[0, j], st[0, 0]) for j in range(4)), "reset stack = the first frame 4 times"
    assert torch.equal(st[1], ds.frames[e0 + 2:e0 + 6].float() / 255)
    act, nxt, valid = ds.windows(i, 4)
    assert valid.tolist() == [[True] * 4, [True] * 4, [True, True, False, False]]
    assert nxt[1].tolist() == [e0 + 6, e0 + 7, e0 + 8, e0 + 9] and nxt[2].tolist() == [e1 - 1, e1, e1, e1]
    assert act[1].tolist() == ds.index["action"][e0 + 5:e0 + 9].tolist() and act.min() >= 0
    return {"episodes": meta["episodes"], "airborne_share": round(float(ds.index["airborne"].mean()), 3)}


def check_training(out: Path) -> dict:
    import copy

    from .data import Dataset
    from .models import KINDS, Predictor, load_encoder_file, make_encoder
    from .probe import LinearProbes, REG_TARGETS, effective_rank
    from .train import next_loss, train_encoder

    ds = Dataset(out / "data")
    init = make_encoder(0).state_dict()
    for kind in KINDS:
        train_encoder(kind, ds, out / "enc", epochs=1, seed=0, batch=64)
        sd = load_encoder_file(out / "enc" / f"{kind}.pt")["state_dict"]
        assert all(torch.equal(sd[k], init[k]) for k in init) == (kind == "random"), kind
    torch.use_deterministic_algorithms(False)
    enc = make_encoder(0)
    target, pred = copy.deepcopy(enc), Predictor()  # requires_grad left on: next_loss itself must block it
    next_loss(ds, torch.arange(40, 72), enc, target, pred)[0].backward()
    assert all(p.grad is None for p in target.parameters()) and all(p.grad is not None for p in enc.parameters())
    z = np.random.default_rng(0).normal(size=(3000, 32))
    fields = {k: z[:, 0] * 3 + j for j, k in enumerate(REG_TARGETS)} | {"airborne": (z[:, 1] > 0).astype(int)}
    s = LinearProbes(z[:2000], {k: v[:2000] for k, v in fields.items()}).score(z[2000:], {k: v[2000:] for k, v in
                                                                                          fields.items()})
    assert s["x"]["r2"] > 0.999 and s["airborne"]["auc"] > 0.99, s
    t = torch.from_numpy(z)
    assert 31 < effective_rank(t) <= 32 and effective_rank(t[:, :1] * torch.ones(32)) < 1.01
    return {"kinds": list(KINDS)}


def check_hash(out: Path) -> dict:
    from mario_common.snapshot import config_hash, trajectory_config
    from ppo_sb3 import train as ptrain

    def h(a):
        return config_hash(trajectory_config(a, ptrain.HASH_EXCLUDE + ptrain.novelty_hash_exclude(a)))

    d = ptrain.parse_args(["--out", "y", *PPO])
    old = argparse.Namespace(**{k: v for k, v in vars(d).items() if k != "encoder"})
    old_excl = tuple(k for k in ptrain.HASH_EXCLUDE + ptrain.novelty_hash_exclude(d) if k != "encoder")
    assert d.encoder is None and h(d) == config_hash(trajectory_config(old, old_excl))
    e = ptrain.parse_args(["--out", "y", *PPO, "--encoder", str(out / "enc" / "next.pt")])
    assert "encoder" not in trajectory_config(e, ptrain.HASH_EXCLUDE + ptrain.novelty_hash_exclude(e))
    assert refused(lambda: ptrain.parse_args(["--out", "y", "--encoder", "no/such/file.pt"]))
    assert refused(lambda: ptrain.parse_args(["--out", "y", "--fast-layers", "--encoder", str(out / "enc" / "next.pt")]))
    return {"default_resume_hash_unchanged": True}


def check_ppo(out: Path) -> dict:
    from generalization.loaders import load_ppo
    from ppo_sb3 import train as ptrain
    from ppo_sb3.features import FrozenEncoderMLP

    from .models import FrozenCode, load_encoder_file

    enc, run = out / "enc" / "next_copy.pt", out / "ppo_enc"
    shutil.copy(out / "enc" / "next.pt", enc)
    assert ptrain.main(["--out", str(run), *PPO, "--encoder", str(enc), "--snapshot-every", "128", "--keep-snapshot"]) == 0
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    info = s["config"]["encoder"]
    assert s["status"] == "finished" and info["kind"] == "next" and info["unchanged"] is True
    assert s["config"]["ppo"]["features_extractor"] == "FrozenEncoderMLP"
    # another encoder on resume is refused
    s["status"] = "running"
    (run / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    assert refused(lambda: ptrain.main(["--out", str(run), *PPO, "--encoder", str(out / "enc" / "random.pt"),
                                        "--snapshot-every", "128", "--keep-snapshot", "--resume"])), "wrong encoder"
    # the checkpoint alone is enough
    want = FrozenCode()
    want.load(load_encoder_file(enc))
    enc.unlink()
    pol = load_ppo(run / "checkpoint_final.zip", "cpu")
    first = load_ppo(run / "checkpoint_step128.zip", "cpu").model.policy
    p = pol.model.policy
    fe = p.features_extractor
    assert isinstance(fe, FrozenEncoderMLP)
    assert all(torch.equal(v, fe.code.state_dict()[k]) for k, v in want.state_dict().items())
    names = {n for n, _ in p.named_parameters()}
    assert names == {f"{m}.{x}" for m in ("features_extractor.mlp.0", "features_extractor.mlp.2", "action_net", "value_net")
                     for x in ("weight", "bias")}, names
    assert sum(len(g["params"]) for g in p.optimizer.param_groups) == 8
    assert not torch.equal(first.features_extractor.mlp[0].weight, fe.mlp[0].weight), "the MLP did not train"
    obs = np.random.default_rng(0).integers(0, 256, (16, 4, 84, 84), dtype=np.uint8)
    with torch.no_grad():
        logits = p.action_net(fe.mlp(want(torch.from_numpy(obs).float() / 255)))
    assert [pol(o) for o in obs] == logits.argmax(1).tolist()
    return {"trained_parameters": sum(t.numel() for t in p.parameters()), "frozen": info["n_frozen"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"))
    a = p.parse_args(argv)
    tmp = a.out is None
    out = Path(a.out or tempfile.mkdtemp(prefix="state_encoder_selfcheck_")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for d in ("ppo_enc", "enc", "data"):
        shutil.rmtree(out / d, ignore_errors=True)
    try:
        for fn in (check_models, check_data, check_training, check_hash, check_ppo):
            print(f"[state_encoder] {fn.__name__}: OK {fn(out)}", flush=True)
        print("[state_encoder] ALL OK", flush=True)
    finally:
        if tmp:
            shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
