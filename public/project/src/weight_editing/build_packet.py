"""Write the self-contained folder for the editing agent, and our private manifest (which must be elsewhere)."""
from __future__ import annotations

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .common import PACKET_FILES, is_grid, load_source, load_tool, sha256, to_arrays, zero_checkpoint

CONVS = """picture (4, 84, 84)
 -> conv 32 filters 8x8, stride 4 -> ReLU      (32, 20, 20)   protected
 -> conv 64 filters 4x4, stride 2 -> ReLU      (64, 9, 9)     protected
 -> conv 64 filters 3x3, stride 1 -> ReLU      (64, 7, 7)     protected
 -> flatten                                    3136 features: feature c*49 + row*7 + col
"""
PLAIN = "```\n" + CONVS + """ -> Linear 7: 512 outputs -> ReLU              "hidden"       editable
 -> Linear 9: 2 outputs = Q[0], Q[1]                          editable
```
Row 0 is the top of the screen and col 0 the left. Hidden unit h adds
`hidden[h] * (W9[1, h] - W9[0, h])` to Q[1] - Q[0], where W9 is `9.weight`."""
DUELING = "```\n" + CONVS + """ -> value stream:     Linear 512 -> ReLU -> Linear 1 = V      editable
 -> advantage stream: Linear 512 -> ReLU -> Linear 2 = A      editable
Q = V + A - mean(A)
```
Row 0 is the top of the screen and col 0 the left. V does not affect which action wins."""
FAST = """

The first two convolutions are stored in an equivalent form (`0.conv`, `2.conv`): the input's stride x stride
blocks become channels, then a 2x2 convolution with stride 1. They are protected, so this does not affect you."""
PACKAGES = ("numpy", "torch", "gymnasium", "gym-super-mario-bros", "nes-py")


def check_paths(packet: Path, manifest: Path) -> None:
    for path in (packet, manifest):
        if path.exists():
            raise SystemExit(f"{path} already exists")
    repo = next((d for d in packet.parents if (d / ".git").exists()), None)
    if repo:
        raise SystemExit(f"{packet} is inside the git repository {repo}; the editing agent must not see one")
    if packet in manifest.parents:
        raise SystemExit("the manifest names the source network; it must not be inside the packet")


def build(checkpoint, packet, manifest, episodes: int = 30, max_steps: int = 10, max_calls: int = 20,
          python: str = "python") -> dict:
    packet, manifest, checkpoint = Path(packet).resolve(), Path(manifest).resolve(), Path(checkpoint).resolve()
    check_paths(packet, manifest)
    if not 1 <= max_steps <= max_calls or episodes < 1:
        raise SystemExit("need episodes >= 1 and 1 <= max steps <= max calls")
    ckpt = load_source(checkpoint)
    arrays = to_arrays(ckpt)
    grid = is_grid(ckpt)  # write-from-zero: every array is editable
    dueling = not grid and "9.weight" not in arrays
    editable = [k for k in arrays if grid or int(k.split(".")[0]) >= 7]  # else everything after the convolutions

    (packet / "work").mkdir(parents=True)
    shutil.copy(PACKET_FILES / "mario_tool.py", packet)
    if grid:
        shutil.copy(Path(__file__).parents[1] / "object_grid" / "grid.py", packet)  # the map, exactly as in training
    np.savez(packet / "base.npz", **arrays)
    (packet / "requirements.txt").write_text(
        "".join(f"{p}=={version(p).split('+')[0]}\n" for p in PACKAGES), encoding="utf-8")
    config = {"base_sha": "", "editable": editable, "episodes": episodes, "max_steps": max_steps,
              "max_calls": max_calls, **({"obs": "grid"} if grid else {})}
    (packet / "config.json").write_text(json.dumps(config), encoding="utf-8")  # the tool reads it at import
    config["base_sha"] = load_tool(packet).weights_sha(arrays)
    (packet / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    if grid:
        table = ["| array | shape |", "|---|---|", *(f"| `{k}` | {v.shape} |" for k, v in arrays.items())]
    else:
        table = ["| array | shape | editable | mean abs value |", "|---|---|---|---|"]
        table += [f"| `{k}` | {v.shape} | {'yes' if k in editable else 'no'} | {np.abs(v).mean():.4f} |"
                  for k, v in arrays.items()]
    text = (PACKET_FILES / ("README_zero.md" if grid else "README.md")).read_text(encoding="utf-8")
    for key, value in {
            "PYTHON": f'"{python}"' if " " in python else python, "MAX_STEPS": max_steps, "MAX_CALLS": max_calls, "EPISODES": episodes, "GAMMA": ckpt["config"]["gamma"],
            "EDITABLE": ", ".join(f"`{k}`" for k in editable), "ARRAYS": "\n".join(table), "EXAMPLE": editable[-1],
            "HIDDEN": "the value stream's 512 activations, then the advantage stream's 512" if dueling
            else f"the 512 activations of Linear {6 if grid else 7} after ReLU",
            "NETWORK": (DUELING if dueling else PLAIN) + (FAST if "0.conv.weight" in arrays else "")}.items():
        text = text.replace(f"@{key}@", str(value))
    (packet / "README.md").write_text(text, encoding="utf-8")

    m = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "packet": str(packet), **config,
         "files": {p.name: sha256(p) for p in sorted(packet.iterdir()) if p.is_file()}}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="weight_editing.py build", description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="pixel DDQN .pt (only read)")
    g.add_argument("--from-zero", action="store_true", help="arm C2: the object-grid network with every weight 0, all "
                   "arrays editable; it is written next to the manifest as <manifest>.zero.pt")
    p.add_argument("--packet", required=True, help="new folder, outside every git repository")
    p.add_argument("--manifest", required=True, help="new .json, NOT inside the packet")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--max-calls", type=int, default=20, help="all scoring calls: baseline, trials and steps")
    p.add_argument("--python", required=True, help="the Python the agent must use (needs torch and the emulator); "
                   "its path is shown to the agent, so use one that does not name the course")
    a = p.parse_args(argv)
    if a.from_zero:
        check_paths(Path(a.packet).resolve(), Path(a.manifest).resolve())  # before anything is written
        a.checkpoint = Path(a.manifest).with_suffix(".zero.pt")
        if a.checkpoint.exists():
            raise SystemExit(f"{a.checkpoint} already exists")
        a.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(zero_checkpoint(), a.checkpoint)
    m = build(a.checkpoint, a.packet, a.manifest, a.episodes, a.max_steps, a.max_calls, a.python)
    print(f"packet {m['packet']}\nmanifest {Path(a.manifest).resolve()}\neditable {m['editable']}")
    return 0
