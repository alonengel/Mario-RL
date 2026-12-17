"""Shared helpers for offline analysis (no game playing here).

- load_call(call): result dict + trace arrays
- stack_index(trace): for each trace row, the row indices of the 4 pictures in its observation
  (oldest first), or -1 where the picture came from the unrecorded random start.
- obs_for(trace, rows): uint8 array (n, 4, 84, 84) of the observations for those rows
  (only rows whose 4 pictures are all recorded are valid; see valid_rows).
- qh(weights, obs): Q (n, 12) and hidden (n, 512) via mario_tool.forward (exact computation).
- write_png(path, img): grayscale uint8 2-D array -> PNG (no PIL needed).
- montage(images, cols, scale): tile images (with 2px separators) for viewing.
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load_call(call):
    folder = ROOT / "log" / "calls" / f"{call:03d}"
    res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    with np.load(folder / "trace.npz") as z:
        tr = {k: z[k] for k in z.files}
    return res, tr


def load_weights(path):
    with np.load(path) as z:
        return {k: z[k].copy() for k in z.files}


def base():
    return load_weights(ROOT / "base.npz")


def stack_index(tr):
    ep, st = tr["episode"], tr["step"]
    n = len(ep)
    idx = np.full((n, 4), -1, dtype=np.int64)
    for i in range(n):
        for j in range(4):  # j = 0 newest
            k = i - j
            if k >= 0 and ep[k] == ep[i] and st[k] == st[i] - j:
                idx[i, 3 - j] = k
            else:
                break
    return idx


def valid_rows(tr):
    return np.flatnonzero((stack_index(tr) >= 0).all(1))


def obs_for(tr, rows):
    idx = stack_index(tr)[rows]
    if (idx < 0).any():
        raise ValueError("some rows have unrecorded pictures in their stack")
    return tr["picture"][idx]  # (n, 4, 84, 84)


def qh(weights, obs, batch=512):
    import torch
    import mario_tool

    tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in weights.items()}
    qs, hs = [], []
    with torch.no_grad():
        for s in range(0, len(obs), batch):
            q, h = mario_tool.forward(tw, torch.from_numpy(np.ascontiguousarray(obs[s:s + batch])))
            qs.append(q.numpy())
            hs.append(h.numpy())
    return np.concatenate(qs), np.concatenate(hs)


def features(weights, obs, batch=512):
    """The 3136 conv features (input of Linear 7) for each observation."""
    import torch
    import torch.nn.functional as F

    w = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in weights.items()}
    out = []
    with torch.no_grad():
        for s in range(0, len(obs), batch):
            x = torch.from_numpy(np.ascontiguousarray(obs[s:s + batch])).float().div_(255.0)
            x = F.relu(F.conv2d(x, w["0.weight"], w["0.bias"], stride=4))
            x = F.relu(F.conv2d(x, w["2.weight"], w["2.bias"], stride=2))
            x = F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)
            out.append(x.numpy())
    return np.concatenate(out)


def write_png(path, img):
    img = np.asarray(img, dtype=np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def montage(images, cols=8, scale=3, sep=2, fill=128):
    images = [np.kron(np.asarray(im, dtype=np.uint8), np.ones((scale, scale), dtype=np.uint8)) for im in images]
    h, w = images[0].shape
    rows = (len(images) + cols - 1) // cols
    out = np.full((rows * (h + sep) - sep, cols * (w + sep) - sep), fill, dtype=np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        out[r * (h + sep): r * (h + sep) + h, c * (w + sep): c * (w + sep) + w] = im
    return out
