"""Replay recorded human games: check them, watch them, or turn them into MP4 videos.

    python -I michel/human_baseline/replay.py --all                          # check every recording
    python -I michel/human_baseline/replay.py <file.json> --show [--speed 2] # watch in a window
    python -I michel/human_baseline/replay.py --all --player michel --mp4    # videos -> ../videos/human/

Check: the stored bytes are played from reset() on a fresh emulator, and the result (frames, max_x, flag,
end x, return) must equal the one saved while playing. "OK" means the recording is a faithful copy of the game.

MP4: the same writer as the project's agent videos (cv2 'mp4v', 60 fps, 2x scale, info bar on top), written
OUTSIDE git to <repo>/../videos/human/<player>/ (videos are git-ignored and too big for the repo).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recording as R  # noqa: E402

REC_DIR = Path(__file__).resolve().parent / "recordings"
VIDEO_DIR = R.REPO.parent / "videos" / "human"
SCALE, BAR_H = 2, 44


def find(args) -> list[Path]:
    paths = [Path(p) for p in args.files]
    if args.all:
        root = REC_DIR / args.player if args.player else REC_DIR
        paths += sorted(root.rglob("*.json"))
    return paths


class Mp4:
    def __init__(self, path: Path, rec: dict) -> None:
        import cv2
        self.cv2 = cv2
        path.parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), R.NES_FPS, (256 * SCALE, 240 * SCALE + BAR_H))
        self.rec = rec
        self.paint = R.recolor_fn(rec.get("look", "plain"))
        self.best = 0

    def frame(self, rgb: np.ndarray, k: int, info: dict, b: int) -> None:
        cv2 = self.cv2
        self.best = max(self.best, int(info.get("x_pos", 0)))
        img = cv2.resize(cv2.cvtColor(self.paint(rgb), cv2.COLOR_RGB2BGR), (256 * SCALE, 240 * SCALE),
                         interpolation=cv2.INTER_NEAREST)
        bar = np.zeros((BAR_H, 256 * SCALE, 3), np.uint8)
        r = self.rec
        look = "" if r.get("look", "plain") == "plain" else " " + r["look"]
        cv2.putText(bar, f"human: {r['player']}  {r['level']}{look}  game {r.get('game_in_session', '?')}",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"frame {k + 1}  x {info.get('x_pos', 0)}  best {self.best}  {R.byte_names(b)}",
                    (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        self.w.write(np.vstack([bar, img]))

    def close(self) -> None:
        self.w.release()


class Viewer:
    def __init__(self, rec: dict, speed: float, scale: int) -> None:
        import tkinter as tk
        from PIL import Image, ImageTk
        self.Image, self.ImageTk = Image, ImageTk
        self.root = tk.Tk()
        self.root.title(f"replay {rec['player']} {rec['level']} (q to quit)")
        self.label = tk.Label(self.root)
        self.label.pack()
        self.status = tk.Label(self.root, font=("Consolas", 12), anchor="w")
        self.status.pack(fill="x")
        self.quit = False
        self.root.bind("<Key-q>", lambda e: setattr(self, "quit", True))
        self.root.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "quit", True))
        self.dt, self.scale, self.t = 1.0 / (R.NES_FPS * speed), scale, time.perf_counter()
        self.paint = R.recolor_fn(rec.get("look", "plain"))

    def frame(self, rgb, k, info, b) -> None:
        if self.quit:
            return
        img = self.Image.fromarray(self.paint(rgb)).resize((256 * self.scale, 240 * self.scale), self.Image.NEAREST)
        self.photo = self.ImageTk.PhotoImage(img)
        self.label.configure(image=self.photo)
        self.status.configure(text=f"frame {k + 1}  x {info.get('x_pos', 0)}  {R.byte_names(b)}")
        self.root.update()
        self.t += self.dt
        time.sleep(max(0.0, self.t - time.perf_counter()))

    def close(self) -> None:
        self.root.destroy()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*")
    p.add_argument("--all", action="store_true", help="every recording (of --player, if given)")
    p.add_argument("--player", default="")
    p.add_argument("--show", action="store_true")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--mp4", action="store_true")
    p.add_argument("--out", type=Path, default=VIDEO_DIR)
    args = p.parse_args()

    paths = find(args)
    if not paths:
        print("no recordings found")
        return 1
    bad = 0
    for path in paths:
        rec = R.load(path)
        sinks = []
        if args.mp4:
            sinks.append(Mp4(args.out / rec["player"] / (path.stem + ".mp4"), rec))
        if args.show:
            sinks.append(Viewer(rec, args.speed, args.scale))
        got = R.replay(rec, (lambda *a: [s.frame(*a) for s in sinks]) if sinks else None)
        for s in sinks:
            s.close()
        ok = R.same_result(got, rec["result"])
        bad += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {path.name}: max_x {got['max_x']} {got['end_reason']} "
              f"({got['frames']} frames)" + ("" if ok else f"   saved: {rec['result']}"), flush=True)
    if args.mp4:
        print(f"videos in {args.out}")
    print(f"{len(paths) - bad} of {len(paths)} recordings replay exactly")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
