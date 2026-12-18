"""Play Super Mario Bros with the keyboard and record every game for the human baseline.

    python -I michel/human_baseline/play_record.py --player michel --level 1-1            # until you close the window
    python -I michel/human_baseline/play_record.py --player michel --level 1-1 --look dark_sky
    python -I michel/human_baseline/play_record.py --player michel --table      # every level of Baruh's table

Keys:  arrows = move / duck / up     X or Space = A (jump)     Z or Shift = B (run, fireball)
       Enter = start the next game   P = pause                 Esc = give up this game (it is still saved)
       close the window = stop the session (the game in progress is saved as "aborted")

Rules, so the numbers can stand next to the agents':
- One game = one life on one level (the env ends at death or the flag), capped at 8,000 frames
  (the agents' 2,000 steps x 4 frames).
- Play as many games as you like: it goes on until you close the window (--games N to stop after N).
- EVERY game is saved, good or bad, also games you give up. Report all of them, never only the best.
- --pad complex12 (default) snaps what you press to the agents' 12 choices (e.g. right+down -> right);
  --pad full keeps the whole controller.
- The game runs at real speed (60 frames per second). The bytes are recorded per frame, so replay.py
  plays the game again exactly and can turn it into an MP4.

Recordings: michel/human_baseline/recordings/<player>/<level>[_<look>]_<UTC time>_g<k>.json (a few KB each).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recording as R  # noqa: E402

OUT = Path(__file__).resolve().parent / "recordings"

KEYMAP = {"right": "right", "left": "left", "up": "up", "down": "down",
          "x": "A", "space": "A", "z": "B", "shift_l": "B", "shift_r": "B"}


class Window:
    def __init__(self, scale: int) -> None:
        self.scale = scale
        self.root = tk.Tk()
        self.root.configure(bg="black")
        self.label = tk.Label(self.root, bg="black")
        self.label.pack()
        self.status = tk.Label(self.root, font=("Consolas", 12), anchor="w", bg="black", fg="white")
        self.status.pack(fill="x")
        tk.Label(self.root, font=("Consolas", 11), anchor="w", bg="black", fg="#ffcc33",
                 text="Arrows = move   X / Space = jump   Z / Shift = run   Enter = start   P = pause   "
                      "Esc = give up").pack(fill="x")
        self.held: set[str] = set()
        self.events: list[str] = []
        self.closed = False
        self.root.bind("<KeyPress>", self._down)
        self.root.bind("<KeyRelease>", self._up)
        self.root.bind("<FocusOut>", lambda e: self.held.clear())
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._photo = None

    def _down(self, e) -> None:
        k = e.keysym.lower()
        if k in KEYMAP:
            self.held.add(KEYMAP[k])
        elif k in ("return", "kp_enter"):
            self.events.append("start")
        elif k == "p":
            self.events.append("pause")
        elif k == "escape":
            self.events.append("giveup")

    def _up(self, e) -> None:
        k = e.keysym.lower()
        if k in KEYMAP:
            self.held.discard(KEYMAP[k])

    def _close(self) -> None:
        self.closed = True

    def pop(self, name: str) -> bool:
        if name in self.events:
            self.events = [e for e in self.events if e != name]
            return True
        return False

    def show(self, rgb, text: str) -> None:
        img = Image.fromarray(rgb).resize((256 * self.scale, 240 * self.scale), Image.NEAREST)
        self._photo = ImageTk.PhotoImage(img)
        self.label.configure(image=self._photo)
        self.status.configure(text=text)
        self.root.update()

    def pump(self) -> None:
        self.root.update()


def wait_for_start(win: Window, rgb, text: str) -> bool:
    win.events.clear()
    win.show(rgb, text)
    while not win.closed:
        win.pump()
        if win.pop("start"):
            return True
        time.sleep(0.01)
    return False


def play_one(win: Window, level: str, look: str, pad: str, label: str) -> tuple[list[int], dict]:
    env = R.make_raw_env(level)
    frame, _ = env.reset()
    paint = R.recolor_fn(look)
    if not wait_for_start(win, paint(frame), f"{label}   press Enter to start"):
        env.close()
        return [], {}
    win.events.clear()
    seq: list[int] = []
    tr = R.Tracker()
    reason = None
    dt = 1.0 / R.NES_FPS
    t_next = time.perf_counter()
    while reason is None:
        if win.closed:
            reason = "aborted"
            break
        if win.pop("giveup"):
            reason = "gave_up"
            break
        if win.pop("pause"):
            win.show(paint(frame), f"{label}   PAUSED (P to continue)")
            while not win.pop("pause") and not win.closed:
                win.pump()
                time.sleep(0.01)
            win.held.clear()
            t_next = time.perf_counter()
            continue
        b = R.combo_byte(win.held)
        if pad == "complex12":
            b = R.snap_complex12(b)
        frame, r, term, trunc, info = env.step(b)
        seq.append(b)
        tr.step(r, info)
        reason = R.end_reason_of(term, trunc, info, tr.frames)
        win.show(paint(frame), f"{label}   x {info.get('x_pos', 0):5d}   best x {tr.max_x:5d}   "
                               f"time {info.get('time', 0):3d}   {R.byte_names(b)}")
        t_next += dt
        lag = t_next - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
        elif lag < -0.25:          # fell far behind (window dragged etc.): don't fast-forward to catch up
            t_next = time.perf_counter()
    env.close()
    return seq, tr.result(reason)


def save(seq: list[int], result: dict, args, level: str, look: str, game: int) -> Path:
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    name = f"{level}" + ("" if look == "plain" else f"_{look}") + f"_{stamp}_g{game}.json"
    path = OUT / args.player / name
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"format": R.FORMAT, "player": args.player, "level": level, "look": look, "pad": args.pad,
           "game_in_session": game, "created_utc": now.isoformat(timespec="seconds"),
           "env_id": f"SuperMarioBros-{level}-v0", "frame_cap": R.FRAME_CAP, "versions": R.versions(),
           "note": args.note, "result": result, "buttons_rle": R.rle_encode(seq)}
    path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--player", required=True, help="who plays (folder name under recordings/)")
    p.add_argument("--level", default="1-1")
    p.add_argument("--look", default="plain", help="plain, or a recolor condition such as dark_sky")
    p.add_argument("--table", action="store_true", help="play every level of the stage-8 table in turn")
    p.add_argument("--games", type=int, default=0, help="games per level; 0 (default) = until you close the window")
    p.add_argument("--pad", choices=("complex12", "full"), default="complex12")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--note", default="", help="free text stored in each recording (e.g. 'first time on 6-4')")
    args = p.parse_args()

    plan = R.TABLE_LEVELS if args.table else [(args.level, args.look)]
    if args.table and args.games == 0:
        p.error("--table needs a number of games per level, e.g. --games 3")
    win = Window(args.scale)
    win.root.title("Mario human baseline - recording (close the window to stop)")
    saved = []
    for level, look in plan:
        games = itertools.count(1) if args.games == 0 else range(1, args.games + 1)
        of = "" if args.games == 0 else f"/{args.games}"
        for g in games:
            if win.closed:
                break
            label = f"{args.player}  {level}{'' if look == 'plain' else ' ' + look}  game {g}{of}"
            seq, result = play_one(win, level, look, args.pad, label)
            if not seq:
                break
            path = save(seq, result, args, level, look, g)
            saved.append((level, look, result))
            print(f"{level:4s} {look:9s} game {g}: max_x {result['max_x']:5d}  {result['end_reason']:8s} "
                  f"{result['seconds']:6.1f}s  -> {path.relative_to(R.REPO)}", flush=True)
    try:
        win.root.destroy()
    except tk.TclError:
        pass
    print(f"\n{len(saved)} games saved this session.")
    for level, look in dict.fromkeys((lv, lk) for lv, lk, _ in saved):
        xs = [r["max_x"] for lv, lk, r in saved if (lv, lk) == (level, look)]
        flags = sum(r["flag_get"] for lv, lk, r in saved if (lv, lk) == (level, look))
        print(f"  {level} {look}: {len(xs)} games, mean furthest x {sum(xs) / len(xs):,.0f}, best {max(xs):,}, flags {flags}")
    print(f"All sessions together:  python -I michel/human_baseline/summarize.py --player {args.player}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
