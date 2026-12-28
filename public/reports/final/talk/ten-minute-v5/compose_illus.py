"""Full illustration clip for the talk (2026-12-27): the game + the controller + what the computer sees + its 12 choices,
the same panel the web explainer draws live, baked into an mp4 so PowerPoint can play it.
usage: python compose_illus.py <clip.mp4> <clip.json> <out.mp4> [max_seconds]
The json is record_clips' log: one entry per decision {f: video frame, b: button byte, s: s(tart)/p(olicy)/e(psilon), q: values or odds, g: map}."""
import bisect, json, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FF = str(next(Path("A:/courses/reinforcement learning/project/venvs/media/Lib/site-packages/imageio_ffmpeg/binaries").glob("ffmpeg*.exe")))
src, js, out = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8")), sys.argv[3]
MAXS = float(sys.argv[4]) if len(sys.argv) > 4 else 25.0
W, H, FPS_IN, STEP = 960, 540, 60, 2            # output 30 fps
INK, BODY, ACC, SOFT, LINE, PAPER = (20, 33, 61), (74, 85, 104), (194, 65, 12), (191, 204, 224), (213, 219, 229), (251, 251, 248)
SLATE, BLUE, EMPTY, GRAY = (91, 101, 119), (37, 99, 168), (227, 232, 240), (154, 165, 184)
F = lambda n, b=False: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if b else "C:/Windows/Fonts/arial.ttf", n)
SETS = [("Nothing", 0), ("Right", 128), ("Right + jump", 129), ("Right + run", 130), ("Right + run + jump", 131), ("Jump", 1), ("Left", 64),
        ("Left + jump", 65), ("Left + run", 66), ("Left + run + jump", 67), ("Down", 32), ("Up", 16)]
log, kind = js["log"], js.get("kind")
fs = [e["f"] for e in log]
ppo, ref, human, cells = kind == "ppo", kind == "reference", kind == "human", kind == "cells"
is_map = any(e.get("g") for e in log)
last_map = None

def pad(d, x0, y0, b, s=1.0):
    """The NES controller (same geometry as the explainer's SVG, viewBox 250x108); lit = pressed."""
    P = lambda x, y: (x0 + x * s, y0 + y * s)
    d.rounded_rectangle([*P(2, 2), *P(248, 106)], radius=9, fill=(217, 217, 214), outline=INK, width=2)
    d.rectangle([*P(41, 42), *P(63, 64)], fill=(43, 47, 58))
    for bit, (x, y) in {16: (41, 20), 32: (41, 64), 64: (19, 42), 128: (63, 42)}.items():
        d.rectangle([*P(x, y), *P(x + 22, y + 22)], fill=ACC if b & bit else (43, 47, 58))
    for bit, cx, lab in ((2, 182, "B run"), (1, 222, "A jump")):
        d.ellipse([*P(cx - 16, 34), *P(cx + 16, 66)], fill=ACC if b & bit else (120, 120, 128))
        d.text(P(cx, 86), lab, font=F(int(12 * s), True), fill=INK, anchor="mm")
    for x, lab in ((98, "Select"), (128, "Start")):
        d.rounded_rectangle([*P(x, 58), *P(x + 22, 67)], radius=4, fill=(43, 47, 58))
        d.text(P(x + 11, 82), lab, font=F(int(10 * s)), fill=INK, anchor="mm")

COMPACT = len(sys.argv) > 5 and sys.argv[5] == "pad"
if COMPACT: W, H = 680, 400

def panel_pad(frame, i):
    """Compact: the game, and the controller to its right with the pressed choice."""
    k = max(0, bisect.bisect_right(fs, i) - 1); e = log[k]
    im = Image.new("RGB", (W, H), PAPER); d = ImageDraw.Draw(im)
    im.paste(frame.resize((400, 375), Image.NEAREST), (0, 12))
    d.text((414, 40), "THE CONTROLLER", font=F(15, True), fill=ACC)
    pad(d, 414, 64, e["b"], s=1.04)
    name = next((n for n, bb in SETS if bb == e["b"]), "")
    d.text((414, 200), "Pressed:", font=F(18), fill=BODY)
    d.text((414, 226), name or "nothing", font=F(24, True), fill=INK)
    return im

def panel(frame, i):
    if COMPACT: return panel_pad(frame, i)
    global last_map
    k = max(0, bisect.bisect_right(fs, i) - 1); e = log[k]
    im = Image.new("RGB", (W, H), PAPER); d = ImageDraw.Draw(im)
    im.paste(frame.resize((400, 375), Image.NEAREST), (16, 16))
    d.text((16, 400), "THE CONTROLLER", font=F(14, True), fill=ACC)
    pad(d, 16, 420, e["b"])
    x0 = 444
    d.text((x0, 16), "WHAT THE COMPUTER SEES", font=F(14, True), fill=ACC)
    if is_map:
        g = e.get("g") or last_map
        last_map = g or last_map
        C = 12
        d.rectangle([x0, 40, x0 + 16 * C, 40 + 13 * C], fill=EMPTY)
        if g:
            for r in range(13):
                for c in range(16):
                    v = int(g[r * 16 + c])
                    if v: d.rectangle([x0 + c * C + 1, 40 + r * C + 1, x0 + c * C + C - 1, 40 + r * C + C - 1], fill={1: SLATE, 2: ACC, 3: BLUE}[v])
        cap = ["A 13 × 16 map from game memory:", "solid · enemy · Mario"]
    else:
        if cells:
            d.rounded_rectangle([x0, 40, x0 + 196, 196], radius=10, fill=INK)
            for r, t in enumerate(["x position", "y position", "speed", "in the air?", "nearest enemy"]):
                d.text((x0 + 16, 52 + r * 28), t, font=F(18, True), fill=PAPER)
        else:
            g = frame.convert("L").resize((84, 84), Image.BILINEAR).resize((156, 156), Image.NEAREST)
            im.paste(g.convert("RGB"), (x0, 40))
        cap = ["84 × 84 gray pixels,", "the last 4 frames"] if not cells else ["From game memory: these five", "numbers = one cell of the table"]
    if human: cap = ["The screen, as the", "person saw it"]
    if ref: cap = ["Random play ignores", "the screen"]
    d.text((x0 + 212, 44), cap[0], font=F(17), fill=BODY); d.text((x0 + 212, 66), cap[1], font=F(17), fill=BODY)
    q, start = e.get("q"), e.get("s") == "s"
    head = ("Warm-up: random presses" if start else "Forced random press (5%)" if e.get("s") == "e" else
            "Its odds for each choice" if ppo else "Its value for each choice: presses the highest" if q else
            "Each choice has odds 1/12 = 8%" if ref else "What the person pressed" if human else "The table's best choice" if cells else "")
    d.text((x0 + 212, 108), "x = " + f"{log[k]['x']:,}", font=F(22, True), fill=INK)
    d.text((x0, 212), head.upper(), font=F(14, True), fill=ACC)
    lo, hi = (min(q), max(q)) if q else (0, 1)
    for j, (name, bb) in enumerate(SETS):
        y = 236 + j * 25; on = bb == e["b"]
        if on: d.rectangle([x0 - 4, y - 2, W - 12, y + 21], fill=(251, 233, 223))
        d.text((x0, y), name, font=F(16, on), fill=INK if on else BODY)
        bx, bw = x0 + 170, 230
        if not (cells or human): d.rectangle([bx, y + 4, bx + bw, y + 16], fill=EMPTY)
        if q and not start:
            frac = q[j] if ppo else (q[j] - lo) / ((hi - lo) or 1)
            d.rectangle([bx, y + 4, bx + max(1, int(frac * bw)), y + 16], fill=ACC if on else GRAY)
            t = f"{round(q[j] * 100)}%" if ppo else f"{q[j]:.2f}".replace("-", "−")
        elif ref and not start:
            d.rectangle([bx, y + 4, bx + int(bw / 12), y + 16], fill=ACC if on else GRAY); t = "8%"
        else:
            t = "pressed" if on else ""
        d.text((bx + bw + 10, y), t, font=F(16, on), fill=INK)
    return im

n_max = int(MAXS * FPS_IN)
dec = subprocess.Popen([FF, "-loglevel", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS_IN // STEP), "-i", "-",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
FW, FH, i = 512, 480, 0
while True:
    buf = dec.stdout.read(FW * FH * 3)
    if len(buf) < FW * FH * 3 or i >= n_max: break
    if i % STEP == 0:
        enc.stdin.write(panel(Image.frombytes("RGB", (FW, FH), buf), i).tobytes())
    i += 1
dec.kill(); enc.stdin.close(); enc.wait()
# poster = the panel at 40% of the clip
print(out, i, "frames read")
