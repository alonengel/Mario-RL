"""Record evaluation episodes of trained agents (or reference policies) as full-colour MP4 videos.

    python public/project/scripts/record_video.py \
        --checkpoint runs/stage-3-reward-shaping/main-gtx1080/ddqn_shaped_1-1_s0/checkpoint_final.pt \
        [--checkpoint <run folder or .zip> ...] [--reference random,always_right] \
        [--levels 1-1,1-2] [--select best,median] [--episodes 3,7] [--n-episodes 30] \
        [--eval-seed 1000] [--eps 0.05] [--start-mode mixed] [--ppo-mode deterministic] \
        [--eval-csv runs/stage-4-generalization/.../eval_levels.csv] \
        [--out ../videos] [--record-dir <git record folder>] \
        [--frame-stride 1] [--device auto] [--allow-unsafe-load]

Protocol: exactly mario_common.evaluate as run by generalization.evaluate_levels (same seed, eps,
mixed random starts, 2,000-step cap, episode i = np.random.default_rng([seed, i])), so episode k
of a video is episode k of eval_levels.csv for the same checkpoint / mode / level / protocol.
1. Pool: the --n-episodes (default 30) protocol rows of this checkpoint x level - taken from an
   --eval-csv (if one has exactly those rows and its summary.json has the same protocol), else
   played now with evaluate() (no recording).
2. Selection: --select best | median | worst | first on the pool (generalization.video.select_episode)
   plus explicit --episodes indices.
3. Recording: evaluate() again on episodes 0..max(selected) with passive taps in the env chain
   (generalization.video); every emulator frame of a selected episode goes to the MP4. The replayed
   row must equal the pool row (max_x, length, flag, return): `matches_eval` in the manifest.

Outputs (NOT in git; videos are large): <out>/<stage>/<run>/<level>_<select>_ep<k>.mp4, a contact
sheet <...>.png (8 frames) and a manifest <...>.json (checkpoint, sha256, commit, episode, max_x,
length, flag, matches_eval, protocol) next to each video, and <out>/<stage>/<run>/index.json.
--record-dir copies the PNGs and JSONs (small) to a git record folder, same <stage>/<run> layout.
<run> = run folder name (+ _step<N> for a non-final checkpoint, + _sampled for sampled PPO), or --label.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

import torch  # noqa: E402

from generalization.loaders import detect_algo, load_checkpoint, make_reference, resolve_checkpoint  # noqa: E402
from generalization.video import (SELECTIONS, contact_sheet, record_episodes, same_episode,  # noqa: E402
                                  select_episode, sha256, write_json)
from mario_common.evaluate import START_MODES, evaluate  # noqa: E402
from mario_common.run_io import git_commit, utc_now  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[4] / "videos"  # next to the clone: <repo>/../videos
CSV_KEYS = ("episode", "return", "length", "max_x", "flag_get", "end_reason")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", default=[], metavar="PATH",
                   help="DDQN .pt / PPO .zip / run folder (-> checkpoint_final.*); repeatable")
    p.add_argument("--label", action="append", default=[],
                   help="optional <run> name per --checkpoint, same order")
    p.add_argument("--reference", default="", help="comma-separated: random, always_right, always_right_jump")
    p.add_argument("--levels", default="1-1,1-2")
    p.add_argument("--select", default="best,median", help=f"comma-separated from {SELECTIONS} (or empty)")
    p.add_argument("--episodes", default="", help="explicit episode indices, comma-separated (e.g. 0,5)")
    p.add_argument("--n-episodes", type=int, default=30, help="size of the protocol pool --select picks from")
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--start-mode", choices=START_MODES, default="mixed")
    p.add_argument("--random-start-max", type=int, default=30)
    p.add_argument("--max-steps-per-episode", type=int, default=2000)
    p.add_argument("--ppo-mode", choices=("deterministic", "sampled"), default="deterministic")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--resize-backend", choices=("torch", "cv2"), default="torch")
    p.add_argument("--eval-csv", action="append", default=[],
                   help="eval_levels.csv of evaluate_levels (repeatable): pool source + cross-check")
    p.add_argument("--stage", default=None, help="<stage> folder (default: the runs/<stage-...> part of the path)")
    p.add_argument("--out", default=None, help=f"video root (default: env MARIO_OUT, else {DEFAULT_OUT})")
    p.add_argument("--record-dir", default=None, help="copy contact sheets + manifests here (git record folder)")
    p.add_argument("--frame-stride", type=int, default=1, help="write every k-th emulator frame; fps = 60/k")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--allow-unsafe-load", action="store_true",
                   help="retry a failed safe torch.load with a full pickle (trusted team checkpoints only)")
    a = p.parse_args(argv)
    a.level_list = [s.strip() for s in a.levels.split(",") if s.strip()]
    a.select_list = [s.strip() for s in a.select.split(",") if s.strip()]
    a.episode_list = [int(s) for s in a.episodes.split(",") if s.strip()]
    a.reference_list = [s.strip() for s in a.reference.split(",") if s.strip()]
    bad = [s for s in a.select_list if s not in SELECTIONS]
    if bad:
        p.error(f"--select: unknown {bad}; choose from {SELECTIONS}")
    if not a.checkpoint and not a.reference_list:
        p.error("nothing to record: pass --checkpoint and/or --reference")
    if a.label and len(a.label) != len(a.checkpoint):
        p.error("--label must be given once per --checkpoint (or not at all)")
    if not a.select_list and not a.episode_list:
        p.error("nothing selected: pass --select and/or --episodes")
    if any(e < 0 for e in a.episode_list):
        p.error("--episodes must be >= 0")
    return a


def _norm(p: str) -> str:
    return str(Path(p).resolve()).lower() if p else ""


def load_csv_pools(paths: list[str], args) -> list[dict]:
    """Rows of every --eval-csv whose summary.json protocol equals ours (else the file is skipped)."""
    pools = []
    want = {"seed": args.eval_seed, "eps": args.eps, "start_mode": args.start_mode,
            "random_start_max": args.random_start_max, "max_steps_per_episode": args.max_steps_per_episode,
            "resize_backend": args.resize_backend}
    for c in paths:
        c = Path(c)
        summ = c.parent / "summary.json"
        proto = json.loads(summ.read_text(encoding="utf-8")).get("protocol", {}) if summ.is_file() else {}
        diff = {k: (proto.get(k), v) for k, v in want.items() if proto.get(k, v) != v}
        if diff:
            print(f"[skip csv] {c}: protocol differs {diff}", flush=True)
            continue
        with open(c, newline="", encoding="utf-8") as fh:
            pools.append({"path": str(c), "rows": list(csv.DictReader(fh))})
    return pools


def _same_checkpoint(row: dict, checkpoint: str, run: str) -> bool:
    """Same file, or (node CSVs, paths replaced by "<run>/out/checkpoint_final.pt") same run + file name."""
    if _norm(row["checkpoint"]) == _norm(checkpoint):
        return True
    return row["label"] == run and row["checkpoint"].replace("\\", "/").rsplit("/", 1)[-1] == Path(checkpoint).name


def pool_from_csv(pools: list[dict], checkpoint: str | None, label: str, mode: str, level: str, n: int):
    for pool in pools:
        rows = [r for r in pool["rows"] if r["level"] == level and r["policy_mode"] == mode
                and (_same_checkpoint(r, checkpoint, label) if checkpoint else r["label"] == label)]
        rows = [r for r in rows if int(r["episode"]) < n]
        if len(rows) == n and sorted(int(r["episode"]) for r in rows) == list(range(n)):
            return sorted(rows, key=lambda r: int(r["episode"])), pool["path"]
    return None, None


def run_name(path: Path, algo: str, mode: str) -> str:
    name = path.parent.name
    if name == "out":  # node layout: <run>/out/checkpoint_final.*
        name = path.parent.parent.name
    if path.stem != "checkpoint_final":
        name += "_" + path.stem.replace("checkpoint_", "")
    if algo == "ppo" and mode == "sampled":
        name += "_sampled"
    return name


def stage_of(path: Path) -> str:
    for part in path.parts:
        if part.startswith("stage-"):
            return part
    return "misc"


def merge_index(path: Path, entries: list[dict]) -> None:
    """index.json = previous entries (other levels / selections) + these, keyed by video path."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    keep = {e["video"]: e for e in old}
    keep.update({e["video"]: e for e in entries})
    write_json(path, sorted(keep.values(), key=lambda e: (e["level"], e["episode"])))


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        device = torch.device(args.device)
    out_root = Path(args.out or os.environ.get("MARIO_OUT") or DEFAULT_OUT).resolve()
    rec_root = Path(args.record_dir).resolve() if args.record_dir else None
    pools = load_csv_pools(args.eval_csv, args)
    commit = git_commit()
    eval_kwargs = {"seed": args.eval_seed, "eps": args.eps, "random_start_max": args.random_start_max,
                   "start_mode": args.start_mode, "max_steps_per_episode": args.max_steps_per_episode,
                   "resize_backend": args.resize_backend}

    jobs = []  # (kind, path or ref name, run, stage)
    for i, ck in enumerate(args.checkpoint):
        path = resolve_checkpoint(ck)
        algo = detect_algo(path)
        mode = "greedy" if algo == "ddqn" else args.ppo_mode
        jobs.append(("checkpoint", path, args.label[i] if args.label else run_name(path, algo, mode),
                     args.stage or stage_of(path)))
    for ref in args.reference_list:
        jobs.append(("reference", ref, ref, "reference"))

    all_ok = True
    for kind, src, run, stage in jobs:
        if kind == "checkpoint":
            pol = load_checkpoint(src, device, ppo_mode=args.ppo_mode, sample_seed=args.sample_seed,
                                  label=run, allow_unsafe=args.allow_unsafe_load)
            ck_info = {"checkpoint": str(src), "sha256": sha256(src), "algo": pol.algo, "policy_mode": pol.mode,
                       "train_step": pol.train_step}
        else:
            pol = make_reference(src)
            ck_info = {"checkpoint": None, "sha256": None, "algo": "reference", "policy_mode": pol.mode,
                       "train_step": None}
        header = f"{stage} | {run} | {pol.algo}/{pol.mode}"
        index = []
        for level in args.level_list:
            t0 = time.perf_counter()
            rows, pool_src = pool_from_csv(pools, str(src) if kind == "checkpoint" else None,
                                           pol.label if kind == "checkpoint" else f"reference/{src}",
                                           pol.mode, level, args.n_episodes)
            if rows is None:
                pol.begin_eval(args.eval_seed)
                kw = dict(eval_kwargs)
                res = evaluate(pol, episodes=args.n_episodes, level=level, on_episode_start=pol.on_episode_start,
                               obs_type=pol.obs_type, **kw)
                rows, pool_src = res["rows"], "evaluate (this run)"
            by_ep = {int(r["episode"]): r for r in rows}
            tags: dict[int, list[str]] = {}
            for s in args.select_list:
                tags.setdefault(select_episode(rows, s), []).append(s)
            for e in args.episode_list:
                tags.setdefault(e, []).append("ep")
            folder = out_root / stage / run
            wanted = {ep: folder / f"{level}_{'-'.join(t)}_ep{ep}.mp4" for ep, t in tags.items()}
            res2, rec = record_episodes(pol, level, wanted, header, eval_kwargs, frame_stride=args.frame_stride)
            rec_rows = {int(r["episode"]): r for r in res2["rows"]}
            for ep, mp4 in sorted(wanted.items()):
                got, ref_row = rec_rows[ep], by_ep.get(ep)
                match = bool(ref_row) and same_episode(got, ref_row)
                all_ok &= match or ref_row is None
                vid = rec.done.get(ep)
                png = contact_sheet(vid, header, level, mp4.with_suffix(".png"))
                man = {"video": str(mp4), "contact_sheet": str(png), "stage": stage, "run": run, "level": level,
                       "select": tags[ep], "episode": ep, **ck_info,
                       "max_x": int(got["max_x"]), "length": int(got["length"]), "flag_get": int(got["flag_get"]),
                       "return": float(got["return"]), "end_reason": got["end_reason"],
                       "default_return": got.get("default_return"), "stall_frac": got.get("stall_frac"),
                       "jump_frac": got.get("jump_frac"), "hack_flags": got.get("hack_flags"),
                       "start_steps": int(got["start_steps"]), "eps_actions": int(got["eps_actions"]),
                       "matches_eval": match if ref_row is not None else None, "pool_source": pool_src,
                       "pool_row": {k: ref_row.get(k) for k in CSV_KEYS} if ref_row else None,
                       "pool_max_x": sorted(int(r["max_x"]) for r in rows),
                       "frames": vid.frames, "fps": rec.fps, "frame_stride": args.frame_stride,
                       "protocol": {**eval_kwargs, "n_episodes": args.n_episodes,
                                    "episode_rng": "np.random.default_rng([seed, episode])",
                                    "evaluator": "mario_common.evaluate"},
                       "device": device.type, "commit": commit, "recorded_at": utc_now()}
                write_json(mp4.with_suffix(".json"), man)
                index.append(man)
                if rec_root is not None:
                    dst = rec_root / stage / run
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(png, dst / png.name)
                    shutil.copy2(mp4.with_suffix(".json"), dst / mp4.with_suffix(".json").name)
                print(f"[{run} | {level} | {'-'.join(tags[ep])} ep {ep}] max_x {got['max_x']} len {got['length']} "
                      f"flag {got['flag_get']} {got['end_reason']} matches_eval={man['matches_eval']} "
                      f"({vid.frames} frames) -> {mp4}", flush=True)
            print(f"  {run} {level}: pool from {pool_src}; {round(time.perf_counter() - t0, 1)} s", flush=True)
        for root in (out_root, rec_root):
            if root is not None:
                merge_index(root / stage / run / "index.json", index)
        del pol
    print("all recorded episodes match their eval rows" if all_ok else "WARNING: some episodes do not match",
          flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
